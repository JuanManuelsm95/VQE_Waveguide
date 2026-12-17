"""
coldplasma_vqe_waveguide.py
────────────────────────────────────────────────────────────────────────────────
Variational Quantum Eigensolver for Rectangular Waveguide Modes
────────────────────────────────────────────────────────────────────────────────

Solves waveguide eigenvalue problems on a 2^nx × 2^ny finite-difference grid
using a variational quantum algorithm (VQA) with IBM Qiskit primitives.

Supports two physical regimes:

  • **Vacuum waveguide** (default):
        (-∂²/∂x² - ∂²/∂y²) Ψ = λ Ψ
    where λ = ω²_cutoff / c².

  • **Cold-plasma-filled waveguide (O-mode)**:
        (-∂²/∂x² - ∂²/∂y² + ωp²(x,y)/c²) E₃ = (ω²/c²) E₃
    where ωp²(x,y) = qe² Ne(x,y) / (me ε₀).

The boundary conditions are Dirichlet (TM modes) or Neumann (TE modes).



Author : Juan Manuel
License: MIT
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector, Operator
from qiskit.primitives import StatevectorEstimator
from scipy.optimize import minimize
from typing import List, Tuple, Callable, Optional
import matplotlib.pyplot as plt
import sys
import importlib.util


class WaveguideModeVQA:
    """
    Variational Quantum Algorithm for solving waveguide modes
    using IBM's Estimator primitive with efficient SparsePauliOp construction.

    Supports both vacuum and plasma-filled (O-mode) waveguides.

    For a plasma-filled waveguide, solves the O-mode eigenvalue problem
    derived from Maxwell's equations in cold magnetised plasma (Eq. 4.9):

        (-∂xx - ∂yy + ωp²(x,y)/c²) E3 = (ω²/c²) E3

    where ωp²(x,y) = qe² Ne(x,y) / (me ε0) is the local plasma frequency
    squared and λ = ω²/c² gives the cutoff frequency for k_z=0.

    For the vacuum case simply omit Ne_func and plasma_density (both default
    to zero), recovering the standard Helmholtz equation.

    NOTE: The O-mode always uses Dirichlet boundary conditions (mode_type='TM').

    Parameters
    ----------
    nx, ny : int
        Number of qubits per spatial dimension (grid is 2^nx × 2^ny).
    n_layers : int
        Base ansatz circuit depth.
    mode_type : str
        'TM' (Dirichlet) or 'TE' (Neumann) boundary conditions.
    ansatz_type : str
        'HEA'  — hardware-efficient ansatz, linear entanglement chain.
        'CIRC' — 'HEA' plus a wrap-around CX(n-1 → 0) closing the chain into a
                 ring (Leong et al., AVS Quantum Sci. 6, 033802 (2024), Eq. 20).
                 Same parameter count as 'HEA'; costs one extra CX per layer.
        'ALT'  — alternating even/odd (brick-layer) entanglement.
    extra_layers_per_mode : int
        Additional circuit layers per mode index (k > 0).
    Lx, Ly : float
        Physical waveguide dimensions in metres.
    Ne_func : callable or None
        Electron density profile Ne(x, y) → float [m⁻³].
    plasma_density : float
        Uniform plasma density [m⁻³] (used when Ne_func is None).
    simulation : str
        'statevector' — exact expectation values via ``StatevectorEstimator``
                        (the default; identical to the previous behaviour).
        'shots'       — finite-shot simulation. Provided by the optional
                        module ``src/shot_simulation.py``; without it this
                        setting raises a RuntimeError.
        Can be changed at runtime with :meth:`set_simulation`.
    shots : int
        Number of measurement shots per circuit ('shots' mode only).
    seed : int or None
        Seed for the sampler's random number generator (reproducible noise).
    """

    def __init__(self, nx: int, ny: int, n_layers: int, mode_type: str = 'TM',
                 ansatz_type: str = 'HEA',
                 extra_layers_per_mode: int = 1,
                 Lx: float = 0.015, Ly: float = 0.010,
                 Ne_func: Optional[Callable[[float, float], float]] = None,
                 plasma_density: float = 0.0,
                 simulation: str = 'statevector',
                 shots: int = 4096,
                 seed: Optional[int] = None):

        if any(not isinstance(v, (int, np.integer)) or v < 2 for v in (nx, ny)):
            raise ValueError('The Pauli-grid solver requires nx, ny >= 2; use sparse references for smaller grids.')
        if not all(np.isfinite(v) and v > 0 for v in (Lx, Ly)):
            raise ValueError('Waveguide lengths must be finite and positive.')
        if mode_type not in ('TM', 'TE'):
            raise ValueError('mode_type must be TM or TE.')
        self.nx = nx
        self.ny = ny
        self.n = nx + ny
        self.mode_type = mode_type
        self.ansatz_type = ansatz_type
        self.n_layers = n_layers
        self.extra_layers_per_mode = extra_layers_per_mode
        self.estimator = StatevectorEstimator()
        self.set_simulation(simulation, shots=shots, seed=seed)

        self.Lx = Lx
        self.Ly = Ly
        self.dx = self.Lx / (2**self.nx)
        self.dy = self.Ly / (2**self.ny)

        # ── Physical constants (SI) ──────────────────────────────────────────
        self.c    = 299792458              # Speed of light [m/s]
        self.qe   = 1.602176634e-19       # Electron charge [C]
        self.me   = 9.1093837015e-31      # Electron mass [kg]
        self.eps0 = 8.8541878128e-12      # Vacuum permittivity [F/m]
        self.B0   = 1.0                   # Background magnetic field [T]

        # ── Plasma density profile ───────────────────────────────────────────
        if Ne_func is not None:
            self.Ne_func = Ne_func
        elif plasma_density > 0.0:
            self.Ne_func = lambda x, y: plasma_density   # uniform
        else:
            self.Ne_func = lambda x, y: 0.0              # vacuum

        # Pre-compute Vp(x,y) = ωp²(x,y)/c² on the grid (flat, row-major).
        self.plasma_potential_flat = self._compute_plasma_potential()
        self.plasma_enabled = np.any(self.plasma_potential_flat > 0.0)

        self.M_dense = self._build_mode_matrix_dense()
        self.H_ops, self.V_dense, self.W_dense = self._build_operators()

        self.optimized_states = []
        self.optimized_circuits = []   # ansatz circuits of solved modes
        self.eigenvalues = []

    # ──────────────────────────────────────────────────────────────────────────
    # Simulation backend switch
    # ──────────────────────────────────────────────────────────────────────────

    def set_simulation(self, simulation: str, shots: Optional[int] = None,
                       seed: Optional[int] = None):
        """
        Switch between exact and finite-shot simulation at runtime.

        Parameters
        ----------
        simulation : str
            'statevector' (exact expectation values) or 'shots' (multinomial
            sampling with ``self.shots`` shots per measurement circuit).
        shots : int, optional
            New shot count; keeps the current one if omitted.
        seed : int, optional
            Reseeds the sampler (also resets its RNG stream, so two solvers
            configured with the same seed produce identical noise).
        """
        if simulation not in ('statevector', 'shots'):
            raise ValueError(
                f"simulation must be 'statevector' or 'shots', got {simulation!r}")
        if simulation == 'shots' and not _SHOT_BACKEND:
            raise RuntimeError("simulation='shots' needs the optional module "
                               "src/shot_simulation.py, which was not found.")
        self.simulation = simulation
        if shots is not None:
            self.shots = int(shots)
        elif not hasattr(self, 'shots'):
            self.shots = 4096
        self.seed = seed
        self.sampler = self._make_sampler(seed) if _SHOT_BACKEND else None
        self.objective_evaluations = 0

    @property
    def formulation(self):
        if self.plasma_enabled and self.mode_type == 'TE':
            return 'scalar Neumann potential model; not the PEC ordinary polarization'
        return 'ordinary PEC cutoff (k_z=0)' if self.plasma_enabled else 'vacuum '+self.mode_type+' cutoff'

    def set_shift_implementation(self, implementation='incrementer'):
        """Select explicit modular incrementer gates or the legacy dense instruction."""
        if implementation not in ('dense', 'incrementer'):
            raise ValueError('Use dense or incrementer shifts.')
        self._shift_implementation = implementation

    def set_uniform_plasma_shortcut(self, enabled=True):
        if not isinstance(enabled, (bool, np.bool_)):
            raise ValueError('Shortcut flag must be Boolean.')
        self._uniform_plasma_shortcut = bool(enabled)

    def _constant_plasma_offset(self):
        if (getattr(self, '_uniform_plasma_shortcut', False) and self.plasma_enabled
                and np.all(self.plasma_potential_flat == self.plasma_potential_flat[0])):
            return float(self.plasma_potential_flat[0])
        return None

    def resource_report(self):
        """Ordinary objective calls since setup/reset (no per-shot accounting)."""
        return dict(objective_evaluations=self.objective_evaluations,
                    scope='ordinary cost_function calls')

    # ──────────────────────────────────────────────────────────────────────────
    # Pauli operator helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _get_id_op(self, n: int) -> SparsePauliOp:
        """Returns Identity operator on n qubits: I^n"""
        if n == 0:
            return SparsePauliOp(["I"], coeffs=[1.0])
        return SparsePauliOp("I" * n)

    def _get_x_op(self) -> SparsePauliOp:
        """Returns Pauli X operator"""
        return SparsePauliOp("X")

    def _get_i0_op(self, n: int) -> SparsePauliOp:
        """Returns Projector |0><0| on n qubits: I0 = 0.5 * (I + Z)"""
        if n <= 0:
            return self._get_id_op(0)
        op_proj = 0.5 * (SparsePauliOp("I") + SparsePauliOp("Z"))
        full_op = op_proj
        for _ in range(n - 1):
            full_op = full_op.tensor(op_proj)
        return full_op

    # ──────────────────────────────────────────────────────────────────────────
    # Plasma potential
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_plasma_potential(self) -> np.ndarray:
        """
        Evaluates the O-mode plasma potential Vp(x,y) = ωp²(x,y)/c² on every
        grid point and returns a flat (row-major) array of length Ny*Nx.

        Grid points are at cell centres: x_i = (i+0.5)*dx, y_j = (j+0.5)*dy.
        """
        Nx = 2**self.nx
        Ny = 2**self.ny
        prefactor = self.qe**2 / (self.me * self.eps0 * self.c**2)

        Vp = np.zeros((Ny, Nx))
        for j in range(Ny):
            y = (j + 0.5) * self.dy
            for i in range(Nx):
                x = (i + 0.5) * self.dx
                Vp[j, i] = prefactor * self.Ne_func(x, y)

        return Vp.flatten()

    # ──────────────────────────────────────────────────────────────────────────
    # Hamiltonian construction
    # ──────────────────────────────────────────────────────────────────────────

    def _build_operators(self) -> Tuple[List[SparsePauliOp], np.ndarray, np.ndarray]:
        """
        Constructs the Hamiltonian terms using SparsePauliOp logic.
        Returns (H_ops, V_dense, W_dense) where V and W are cyclic shift unitaries.
        """
        nx, ny = self.nx, self.ny
        op_X = self._get_x_op()
        op_I2 = self._get_id_op(1)

        b = 1 if self.mode_type == 'TM' else -1
        scale_factor_x = 1 / (self.dx**2)
        scale_factor_y = 1 / (self.dy**2)
        H_ops = []

        # Term 0: -I^(N-1) ⊗ X
        h0 = self._get_id_op(ny + nx - 1).tensor(op_X) * -1
        h0 = scale_factor_x * h0
        H_ops.append(h0)

        # Term 1: -I^(ny-1) ⊗ X ⊗ I^(nx)
        h1 = self._get_id_op(ny - 1).tensor(op_X).tensor(self._get_id_op(nx)) * -1
        h1 = scale_factor_y * h1
        H_ops.append(h1)

        # Term 2: -I^(N-1) ⊗ X
        h2 = self._get_id_op(ny + nx - 1).tensor(op_X) * -1
        h2 = scale_factor_x * h2
        H_ops.append(h2)

        # Term 3: Iy ⊗ I0^(nx-1) ⊗ X
        h3 = self._get_id_op(ny).tensor(self._get_i0_op(nx - 1)).tensor(op_X)
        h3 = scale_factor_x * h3
        H_ops.append(h3)

        # Term 4: b*Iy ⊗ I0^(nx-1) ⊗ I
        h4 = self._get_id_op(ny).tensor(self._get_i0_op(nx - 1)).tensor(op_I2) * b
        h4 = scale_factor_x * h4
        H_ops.append(h4)

        # Term 5: -I^(ny-1) ⊗ X ⊗ I^(nx)
        h5 = self._get_id_op(ny - 1).tensor(op_X).tensor(self._get_id_op(nx)) * -1
        h5 = scale_factor_y * h5
        H_ops.append(h5)

        # Term 6: I0^(ny-1) ⊗ X ⊗ Ix
        h6 = self._get_i0_op(ny - 1).tensor(op_X).tensor(self._get_id_op(nx))
        h6 = scale_factor_y * h6
        H_ops.append(h6)

        # Term 7: b*I0^(ny-1) ⊗ I^(nx+1)
        h7 = self._get_i0_op(ny - 1).tensor(self._get_id_op(nx + 1)) * b
        h7 = scale_factor_y * h7
        H_ops.append(h7)

        Px = self._cyclic_shift_matrix(self.nx)
        Py = self._cyclic_shift_matrix(self.ny)
        Iy_dense = np.eye(2**self.ny)
        Ix_dense = np.eye(2**self.nx)

        V_dense = np.kron(Iy_dense, Px)
        W_dense = np.kron(Py, Ix_dense)

        V_dense = Operator(V_dense).to_instruction()
        W_dense = Operator(W_dense).to_instruction()

        return H_ops, V_dense, W_dense

    def _cyclic_shift_matrix(self, n_qubits: int) -> np.ndarray:
        """Constructs the cyclic shift matrix on n_qubits."""
        N = 2**n_qubits
        P = np.zeros((N, N))
        for i in range(N):
            P[(i + 1) % N, i] = 1
        return P

    def _build_1d_matrix(self, n_qubits: int, boundary: str, step_size: float) -> np.ndarray:
        """Builds 1D finite-difference matrix with specified boundary conditions."""
        N = 2**n_qubits
        M = np.zeros((N, N))
        if boundary == 'D':
            M[0, 0] = 3; M[0, 1] = -1; M[-1, -1] = 3; M[-1, -2] = -1
        else:
            M[0, 0] = 1; M[0, 1] = -1; M[-1, -1] = 1; M[-1, -2] = -1
        for i in range(1, N - 1):
            M[i, i - 1] = -1; M[i, i] = 2; M[i, i + 1] = -1
        return M / (step_size**2)

    def _build_mode_matrix_dense(self) -> np.ndarray:
        """
        Constructs the dense operator matrix for eigenvalue checking.

        Vacuum case  : M = -∂xx - ∂yy                (standard Helmholtz)
        Plasma O-mode: M = -∂xx - ∂yy + diag(Vp)     (Eq. 4.9)
        """
        if self.mode_type == 'TM':
            Mx = self._build_1d_matrix(self.nx, 'D', self.dx)
            My = self._build_1d_matrix(self.ny, 'D', self.dy)
        else:
            Mx = self._build_1d_matrix(self.nx, 'N', self.dx)
            My = self._build_1d_matrix(self.ny, 'N', self.dy)
        Iy = np.eye(2**self.ny)
        Ix = np.eye(2**self.nx)
        M = np.kron(Iy, Mx) + np.kron(My, Ix)

        if self.plasma_enabled:
            M += np.diag(self.plasma_potential_flat)

        return M

    # ──────────────────────────────────────────────────────────────────────────
    # Ansatz
    # ──────────────────────────────────────────────────────────────────────────

    def _effective_layers(self, k: int) -> int:
        """Returns ansatz depth for mode k; grows only for k > 0."""
        return self.n_layers + self.extra_layers_per_mode * max(0, k)

    def ansatz(self, params: np.ndarray, k: int = 0) -> QuantumCircuit:
        """Constructs the variational ansatz circuit."""
        qc = QuantumCircuit(self.n)
        param_idx = 0
        n_layers = self._effective_layers(k)

        for _ in range(n_layers):
            for qubit in range(self.n):
                qc.ry(params[param_idx], qubit)
                param_idx += 1

            if self.ansatz_type in ('HEA', 'CIRC'):
                for qubit in range(self.n - 1):
                    qc.cx(qubit, qubit + 1)
                # Ring closure: gives qubit 0 — the only qubit that is never a
                # CX target in the linear chain — dependence on every other
                # parameter in the layer, and matches the periodicity of the
                # V/W cyclic-shift operators the cost is measured under.
                if self.ansatz_type == 'CIRC' and self.n > 2:
                    qc.cx(self.n - 1, 0)
            else:
                for qubit in range(0, self.n - 1, 2):
                    qc.cx(qubit, qubit + 1)
                for qubit in range(1, self.n - 1, 2):
                    qc.cx(qubit, qubit + 1)

        return qc

    def apply_transform(self, qc: QuantumCircuit, transform: str) -> QuantumCircuit:
        """Apply V or W unitary transform to circuit."""
        if getattr(self, '_shift_implementation', 'dense') == 'incrementer':
            if transform == 'V': return append_incrementer(qc, range(self.nx))
            if transform == 'W': return append_incrementer(qc, range(self.nx, self.n))
            return qc
        if transform == 'V':
            qc.append(self.V_dense, qc.qubits)
        elif transform == 'W':
            qc.append(self.W_dense, qc.qubits)
        return qc

    # ──────────────────────────────────────────────────────────────────────────
    # Cost function
    # ──────────────────────────────────────────────────────────────────────────

    def cost_function(self, params: np.ndarray, k: int, beta: float) -> float:
        """
        Calculates the cost function for given parameters and mode index k.

        H = -∂²/∂x² - ∂²/∂y² + Vp(x,y)

        beta=0 returns raw energy. Nonzero beta also penalizes the vacuum
        TE constant state, including at k=0, in both simulation backends.

        Dispatches on ``self.simulation``:

        'statevector' — exact expectation values (Estimator primitive).
        'shots'       — measurement samples; optional backend in
                        ``src/shot_simulation.py``.
        """
        self.objective_evaluations += 1
        if self.simulation == 'shots':
            return self._cost_function_shots(params, k, beta)
        return self._cost_function_statevector(params, k, beta)

    def _cost_function_statevector(self, params: np.ndarray, k: int, beta: float) -> float:
        """
        Exact cost: the differential part is evaluated via Pauli operators with
        cyclic-shift unitaries; the plasma potential ⟨ψ|Vp|ψ⟩ is computed
        directly from the statevector (diagonal in position space).
        """
        qc = self.ansatz(params, k)

        cost = 4.0 * (self.dx**2 + self.dy**2) / (2 * (self.dx**2 * self.dy**2))

        # Differential operator terms (0-1: no transform, 2-4: V, 5-7: W)
        circuits = []
        for i in range(len(self.H_ops)):
            qc_transformed = qc.copy()
            if 2 <= i <= 4:
                qc_transformed = self.apply_transform(qc_transformed, 'V')
            elif i >= 5:
                qc_transformed = self.apply_transform(qc_transformed, 'W')
            circuits.append(qc_transformed)

        pubs = [(circuits[i], self.H_ops[i]) for i in range(len(self.H_ops))]
        job = self.estimator.run(pubs)
        result = job.result()

        for i in range(len(result)):
            cost += float(result[i].data.evs)

        # Plasma potential term: ⟨ψ|Vp|ψ⟩
        if self.plasma_enabled:
            state = Statevector(qc).data
            plasma_ev = np.real(np.vdot(state, self.plasma_potential_flat * state))
            cost += plasma_ev

        # beta=0 always exposes the raw physical energy.
        if beta and self._has_constant_null_mode():
            state = Statevector(qc).data
            cost += beta * abs(np.sum(state))**2 / state.size

        # Orthogonality penalty for excited states
        if beta and k > 0:
            state = Statevector(qc).data
            for i in range(k):
                overlap = np.abs(np.vdot(self.optimized_states[i], state))**2
                cost += beta * overlap

        return cost

    # ──────────────────────────────────────────────────────────────────────────
    # Optimisation
    # ──────────────────────────────────────────────────────────────────────────

    def _has_constant_null_mode(self) -> bool:
        """Only the vacuum Neumann problem has the constant gauge mode."""
        return self.mode_type == 'TE' and not self.plasma_enabled

    def deflation_penalty(self) -> float:
        """Geometry-scaled bound exceeding every spectral gap; no eigensolve."""
        return 2.0 * float(np.max(np.sum(np.abs(self.M_dense), axis=1)))

    def _initial_parameters(self, k, attempt, rng):
        """Initialization hook shared by random and warm-start solvers."""
        return rng.uniform(-np.pi, np.pi, self.n * self._effective_layers(k))

    def _mode_overlaps(self, params, k):
        """Independent validation overlaps (sampled by the optional shot backend)."""
        qc = self.ansatz(params, k)
        if self.simulation == 'statevector':
            state = Statevector(qc).data
            values = [float(abs(np.vdot(v, state))**2)
                      for v in self.optimized_states[:k]]
            if self._has_constant_null_mode():
                values.append(float(abs(np.sum(state))**2 / state.size))
            return values
        return self._shot_mode_overlaps(qc, k)

    def optimize_mode(self, k: int, method: Optional[str] = None, *,
                      max_attempts: int = 5, maxiter: int = 400,
                      n_sweeps: int = 20, residual_tol: float = 0.05,
                      overlap_tol: float = 0.01, seed: Optional[int] = None,
                      verbose: bool = True) -> Tuple[float, np.ndarray, List[float]]:
        """Solve modes in order, accepting only finite positive raw energies.

        Statevector results must meet relative eigenpair-residual and overlap
        tolerances. The optional shot backend validates with its own sampled
        estimates instead (see ``src/shot_simulation.py``).
        Failed attempts never enter the deflation history. Acceptance does not
        certify that a local optimizer found the lowest remaining eigenmode.
        Details of every attempt are saved in ``last_optimization_diagnostics``.
        """
        if not isinstance(k, (int, np.integer)) or k < 0 or k != len(self.optimized_states):
            raise ValueError('Solve modes in order k=0,1,2,...; k must equal the stored mode count.')
        if min(max_attempts, maxiter, n_sweeps) < 1:
            raise ValueError('Optimization budgets must be positive.')
        if not np.isfinite(residual_tol) or residual_tol <= 0 or not 0 < overlap_tol < 1:
            raise ValueError('Residual tolerance must be positive and overlap tolerance in (0,1).')
        method = method or ('L-BFGS-B' if self.simulation == 'statevector'
                            else self._shot_default_method)
        extension = _EXTRA_OPTIMIZERS.get(method.upper())
        rng = np.random if seed is None else np.random.default_rng(seed)
        beta = self.deflation_penalty()
        scale = beta / 2.0
        floor = 64 * np.finfo(float).eps * scale
        self.last_optimization_diagnostics = []
        for attempt in range(max_attempts):
            history = []
            x0 = self._initial_parameters(k, attempt, rng)
            def callback(x):
                history.append(float(self.cost_function(x, k, beta)))
            if extension is not None:      # optimisers registered by optional modules
                result, history = extension(self, k, x0, beta, n_sweeps)
            else:
                options = {'maxiter': maxiter}
                if method.upper() == 'L-BFGS-B':
                    options.update(ftol=1e-12, gtol=1e-8)
                result = minimize(lambda x: self.cost_function(x, k, beta) / scale,
                                  x0, method=method, callback=callback, options=options)
            params = np.asarray(result.x)
            if not np.all(np.isfinite(params)) or not np.isfinite(result.fun):
                self.last_optimization_diagnostics.append({'accepted': False, 'reason': 'nonfinite optimizer result'})
                continue
            # Re-evaluate without penalties and independently of noisy selection.
            energy = float(self.cost_function(params, k, 0.0))
            overlaps = self._mode_overlaps(params, k)
            residual = None
            certificate = None
            if self.simulation == 'statevector':
                state = Statevector(self.ansatz(params, k)).data
                residual = float(np.linalg.norm(self.M_dense @ state - energy * state)
                                 / max(abs(energy), floor))
            else:
                residual, certificate = self._shot_residual(params, k, energy, floor, max_attempts)
            accepted = (np.isfinite(energy) and energy > floor
                        and all(np.isfinite(v) and v <= overlap_tol for v in overlaps)
                        and (residual is None or residual <= residual_tol))
            diag = dict(accepted=bool(accepted), energy=energy, beta=beta,
                        relative_residual=residual, overlap_bounds=overlaps,
                        validation_backend=self.simulation, attempt=attempt + 1,
                        residual_certificate=certificate, eigenpair_residual_checked=residual is not None)
            self.last_optimization_diagnostics.append(diag)
            if verbose:
                print(f"Attempt {attempt+1}: energy={energy:.6g}, residual={residual}, accepted={accepted}")
            if not accepted:
                continue
            if not history:
                history.append(float(self.cost_function(params, k, beta)))
            circuit = self.ansatz(params, k)
            self.optimized_states.append(Statevector(circuit).data)
            self.optimized_circuits.append(circuit)
            self.eigenvalues.append(energy)
            return energy, params, history
        raise RuntimeError(f'Mode {k} failed validation after {max_attempts} attempts; '
                           'no state was stored. Inspect last_optimization_diagnostics, '
                           'or increase the ansatz/budget.')

    def reconstruct_field(self, params: np.ndarray, k: int) -> np.ndarray:
        """Reconstructs the 2D field distribution from optimised parameters."""
        qc = self.ansatz(params, k)
        state = Statevector(qc).data
        field_2d = -np.real(state.reshape(2**self.ny, 2**self.nx))
        return field_2d

    def compute_cutoff_frequency(self, eigenvalue: float) -> float:
        """Computes the cutoff frequency [Hz] from the eigenvalue."""
        if not np.isfinite(eigenvalue) or eigenvalue < 0:
            raise ValueError('A cutoff frequency requires a finite nonnegative eigenvalue.')
        return (self.c * np.sqrt(eigenvalue)) / (2 * np.pi)

    def print_plot_parameters(self, k, eigenvalue, params):
        """Prints summary and plots the field distribution for mode k."""
        print(f"\nMode {k} Result:")
        print(f"Eigenvalue λ = ω²/c² : {eigenvalue:.9f} m⁻²")

        if self.plasma_enabled:
            f_wave = self.compute_cutoff_frequency(eigenvalue)
            print(f"Wave frequency  ω/(2π)  : {f_wave / 1e9:.6f} GHz")
            print(f"(Plasma mode: eigenvalue includes ωp²/c² shift)")
        else:
            f_cutoff = self.compute_cutoff_frequency(eigenvalue) / 1e9
            print(f"Cutoff Freq : {f_cutoff:.9f} GHz")

        # Classical reference
        classical_eigs = np.sort(np.linalg.eigvalsh(self.M_dense))
        classical_eigs = [x for x in classical_eigs if x > 1] #This is because a wrong convergence of a non-physical TE mode
        exact_eig = classical_eigs[k]
        f_nume = self.compute_cutoff_frequency(exact_eig) / 1e9
        error_nume = abs(self.compute_cutoff_frequency(eigenvalue) / 1e9 - f_nume) / abs(f_nume) * 100
        print(f"\nNumerical Eigenvalue (dense) : {exact_eig:.9f} m⁻²")
        print(f"Cutoff / wave freq (numerical): {f_nume:.9f} GHz")
        print(f"Relative Error vs numerical   : {error_nume:.9f}%")

        if not self.plasma_enabled:
            f_cutoff = self.compute_cutoff_frequency(eigenvalue) / 1e9
            if self.Lx != 0.008 or self.Ly != 0.008:
                if self.mode_type == 'TE':
                    theo = [9.9931, 14.9896]
                else:
                    theo = [18.0153, 24.9827]
            else:
                if self.mode_type == 'TE':
                    theo = [0.0000001, 18.616864966978948]
                else:
                    theo = [18.616864966978948, 36.51835726525253]
            if k < len(theo):
                error_theo = abs(f_cutoff - theo[k]) / abs(theo[k]) * 100
                print(f"Relative Error vs theoretical : {error_theo:.9f}%")

        # Plot field distribution
        plt.style.use('seaborn-v0_8-muted')
        field = self.reconstruct_field(params, k)

        # Field amplitude figure
        fig1, ax1 = plt.subplots(figsize=(6, 5))
        im1 = ax1.imshow(field, cmap='jet', interpolation='antialiased',
                         extent=[0, self.Lx * 1e3, 0, self.Ly * 1e3], origin='lower')
        ax1.set_xlabel('x [mm]')
        ax1.set_ylabel('y [mm]')
        fig1.colorbar(im1, ax=ax1, label='Field amplitude', orientation='horizontal')
        fig1.tight_layout()
        fig1.savefig(f"{self.mode_type}_mode{k}.pdf", dpi=300, bbox_inches='tight')

        # Plasma density (model) figure
        if self.plasma_enabled:
            fig2, ax2 = plt.subplots(figsize=(6, 5))
            plasma_2d = self.plasma_potential_flat.reshape(2**self.ny, 2**self.nx)
            Ne_2d = plasma_2d * self.c**2 * self.me * self.eps0 / self.qe**2
            im2 = ax2.imshow(Ne_2d, cmap='hot', interpolation='antialiased',
                             extent=[0, self.Lx * 1e3, 0, self.Ly * 1e3])
            ax2.set_title('Plasma density Nₑ(x,y)')
            ax2.set_xlabel('x [mm]')
            ax2.set_ylabel('y [mm]')
            fig2.colorbar(im2, ax=ax2, label='Nₑ [m⁻³]', orientation='horizontal')
            fig2.tight_layout()
            fig2.savefig(f"gaussian_model.pdf", dpi=300, bbox_inches='tight')

        plt.show()


    def print_plasma_info(self, eigenvalue):
        """Prints a summary of the plasma configuration and grid parameters."""
        print("=" * 55)
        print("  Plasma-filled waveguide – O-mode solver")
        print("=" * 55)
        print(f"  Grid          : {2**self.nx} x {2**self.ny}  "
              f"({self.nx}+{self.ny} qubits)")
        print(f"  Waveguide     : Lx={self.Lx * 1e3:.1f} mm, "
              f"Ly={self.Ly * 1e3:.1f} mm")
        print(f"  Cell size     : dx={self.dx * 1e6:.2f} µm, "
              f"dy={self.dy * 1e6:.2f} µm")
        print(f"  Plasma        : {'enabled' if self.plasma_enabled else 'vacuum (disabled)'}")
        if self.plasma_enabled:
            Vp = self.plasma_potential_flat
            Ne_factor = self.c**2 * self.me * self.eps0 / self.qe**2
            Ne_vals = Vp * Ne_factor
            print(f"  Ne range      : [{Ne_vals.min():.3e}, "
                  f"{Ne_vals.max():.3e}] m⁻³")
            omega_p_max = self.compute_cutoff_frequency(Vp.max())
            omega_c = self.qe * self.B0 / (self.me * 2 * np.pi)
            print(f"  max ωp/(2π)   : {omega_p_max / 1e9:.3f} GHz")
            print(f"  ωc/(2π)       : {omega_c / 1e9:.3f} GHz")
            print(f"  Refraction idx: "
                  f"{1 - omega_p_max / self.compute_cutoff_frequency(eigenvalue):.3f}")
            print(f"  Eigenvalue = ω²/c²  (O-mode, Eq. 4.9)")
        else:
            print(f"  Eigenvalue = ω_cutoff²/c²  (vacuum Helmholtz)")
        print("=" * 55)

    def plot_converge(self, history, k):
        """Plot convergence history."""
        plt.figure(figsize=(10, 6))
        plt.plot(history, marker='.', linestyle='-', color='b')
        value = np.linalg.eigvalsh(self.M_dense)
        value = [x for x in value if x >= 1]
        plt.plot(range(len(history)), value[k] * np.ones(len(history)),
                 '--', label='Classical Energy')
        plt.xlabel('Iterations')
        plt.ylabel('Cost Function Value')
        plt.title(f'Optimisation Progress (Mode {k})\n'
                  f'Grid: {2**self.nx}x{2**self.ny}, Ansatz: {self.ansatz_type}')
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.legend()
        plt.tight_layout()
        plt.show()


def append_incrementer(circuit, qubits):
    """Exact modular +1 on an LSB-first register, built from (multi-)controlled X
    gates with no dense unitary instruction. Used by the opt-in
    ``set_shift_implementation('incrementer')``."""
    qubits = list(qubits)
    if not qubits:
        raise ValueError('Empty register.')
    for i in range(len(qubits) - 1, 0, -1):
        if i == 1:
            circuit.cx(qubits[0], qubits[i])
        else:
            circuit.mcx(qubits[:i], qubits[i])
    circuit.x(qubits[0])
    return circuit


# ── Optional extensions ─────────────────────────────────────────────────────
# The finite-shot backend lives in src/shot_simulation.py, which is not part of
# the published code. When present it attaches the shot methods to
# WaveguideModeVQA and registers extra optimisers; when absent the solver is
# statevector-only and simulation='shots' raises a RuntimeError.
_EXTRA_OPTIMIZERS = {}
_SHOT_BACKEND = False
if importlib.util.find_spec(__package__ + '.shot_simulation') is not None:
    from . import shot_simulation as _shot_simulation
    _shot_simulation.install(WaveguideModeVQA, _EXTRA_OPTIMIZERS)
    _SHOT_BACKEND = True
