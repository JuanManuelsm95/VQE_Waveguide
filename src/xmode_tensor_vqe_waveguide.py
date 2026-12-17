"""
xmode_tensor_vqe_waveguide.py
────────────────────────────────────────────────────────────────────────────────
Extraordinary-wave (X-mode) solver — full inverse-dielectric-tensor formulation.
────────────────────────────────────────────────────────────────────────────────

Replaces the earlier scalar effective-dielectric solver
(`extraordinary_vqe_waveguide.py`, removed).  Instead of the approximation
−∇²ψ = (ω²/c²) ε_eff(ω) ψ, this module discretises the exact 2-D curl–curl
equation for the axial magnetic field ψ = H₃ of a TE-polarised wave in a cold
magnetised plasma with B₀ ∥ ẑ:

        ∇ × ( ε⊥⁻¹ ∇ × (ψ ẑ) ) · ẑ = (ω²/c²) ψ

with the transverse cold-plasma dielectric tensor in Stix notation

        ε⊥ = [[S, -iD], [iD, S]] ,
        S = 1 − ωp²/(ω²−ωc²) ,   D = (ωc/ω)·ωp²/(ω²−ωc²) ,   ωc = qe·B₀/me .

Written out, the operator is  H(ω)ψ = −∇·(A∇ψ)  with the Hermitian pointwise
coefficient tensor (rotated inverse dielectric)

        A_xx = A_yy = S/(S²−D²) ,      A_xy = −A_yx = i·D/(S²−D²) ,

discretised with forward differences D̂ so that  H = D̂† A D̂  is Hermitian by
construction (summation by parts).  The eigenvalues of the pointwise tensor A
are 1/R and 1/L (R = S+D, L = S−D), so A ≻ 1 wherever the X-mode propagates on
the upper branch.  In the continuum this operator reproduces the textbook
dispersion n² = RL/S for uniform plasma, and the gyrotropic (imaginary) part
acts through density gradients in the interior AND through the PEC boundary flux.  (Away from walls, forward/backward cross terms also have a truncation
remainder. Physical boundary gyrotropy need not vanish with refinement.)

The PEC condition is n·A∇ψ=0 (tensor flux), reducing to Neumann in vacuum; in the
vacuum limit H(ω) reduces EXACTLY to the parent's TE Helmholtz matrix M_dense
(checked by `vacuum_reference_error`).

────────────────────────────────────────────────────────────────────────────────
Two structural points (both bite silently if ignored)
────────────────────────────────────────────────────────────────────────────────
1.  REALIFICATION.  The Ry+CX ansatz prepares REAL statevectors, but H(ω) is
    complex Hermitian: a real trial state only measures the symmetric part
    ½(H+Hᵀ), whose ground energy is ≥ the true one (cf. notebook 09, where the
    same trap appears as `np.real(op.coeffs)`).  The VQE therefore minimises
    the real symmetric doubled operator on ONE EXTRA qubit,

            H' = [[Re H, −Im H], [Im H, Re H]]  =  I⊗Re H − (iY)⊗Im H ,

    which carries the identical spectrum (each eigenvalue twice); the physical
    complex state is recovered as ψ = w[:N] + i·w[N:].

2.  SELF-CONSISTENCY BY BISECTION.  A(ω) depends on the eigenvalue, so the
    problem is a nonlinear eigenproblem.  Above the R-cutoff

            ω_R = ωc/2 + sqrt(ωc²/4 + ωp,max²)

    the tensor is positive definite and decreases monotonically towards the
    identity, hence every matrix eigenvalue λ_k(ω) decreases monotonically and

            g(ω) = c·sqrt(λ_k(ω)) − ω

    has at most one root per mode index k. Exact bisection needs a valid bracket;
    local VQE estimates do not provide certified signs.
    (Naive fixed-point iteration ω ← c·sqrt(λ_k), including the in-cost update
    of the original draft, oscillates through the stop band and diverges.)
    If g(ω_R⁺) < 0 the requested mode has NO self-consistent solution on the
    upper branch — its cutoff falls in the stop band; the solver raises a
    RuntimeError explaining this rather than returning a number.

The constant vector spans the null space of D̂ (a gauge mode, λ = 0).  The
classical solver drops it with the repo-wide physical filter (λ > 1); the VQE
deflates it with an orthogonality penalty against |+…+⟩, with both copies removed in the realified space.

Author : Juan Manuel  (X-mode tensor extension)
License: MIT
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, List, Optional, Tuple

from scipy.optimize import minimize

from .coldplasma_vqe_waveguide import WaveguideModeVQA
from .pinn_warmstart_vqe import ansatz_statevector


class XModeTensorVQA(WaveguideModeVQA):
    """
    X-mode solver on the full inverse-dielectric-tensor operator
    H(ω) = D̂†A(ω)D̂, with VQE on the realified doubled operator (nx+ny+1 qubits)
    and self-consistency in ω solved by bisection.

    Parameters
    ----------
    nx, ny : int
        Qubits per dimension (grid is 2^nx × 2^ny); the VQE uses nx+ny+1.
    Lx, Ly : float
        Waveguide cross-section [m].
    B0 : float
        Background field along the guide axis [T]; enters via ωc = qe·B0/me.
    Ne_func : callable or None
        Electron density profile Ne(x, y) → [m⁻³].
    plasma_density : float
        Uniform density [m⁻³] used when Ne_func is None.
    n_layers, ansatz_type, extra_layers_per_mode :
        Ansatz controls (identical conventions to the parent).
    """

    def __init__(self, nx: int, ny: int,
                 Lx: float = 0.015, Ly: float = 0.010,
                 B0: float = 1.0,
                 Ne_func: Optional[Callable[[float, float], float]] = None,
                 plasma_density: float = 0.0,
                 n_layers: int = 4, ansatz_type: str = 'HEA',
                 extra_layers_per_mode: int = 1):

        # Parent builds the vacuum TE (Neumann) M_dense — which is exactly the
        # vacuum limit of the tensor operator, and provides the vacuum seeds.
        super().__init__(nx=nx, ny=ny, n_layers=n_layers, mode_type='TE',
                         ansatz_type=ansatz_type,
                         extra_layers_per_mode=extra_layers_per_mode,
                         Lx=Lx, Ly=Ly, plasma_density=0.0)

        self.B0 = B0
        self.omega_c = self.qe * self.B0 / self.me          # ωc [rad/s]

        if Ne_func is not None:
            self.Ne_func_x = Ne_func
        elif plasma_density > 0.0:
            self.Ne_func_x = lambda x, y: plasma_density
        else:
            self.Ne_func_x = lambda x, y: 0.0

        self.wp2_flat = self._compute_wp2()                  # ωp²(x,y) [rad²/s²]
        self.wp2_max = float(self.wp2_flat.max())
        self.plasma_enabled = bool(np.any(self.wp2_flat > 0.0))

        # Forward-difference gradient blocks.  The 1-D step size is passed
        # EXPLICITLY (the original draft inferred it from the qubit count,
        # which silently used dx for the y-derivative whenever nx == ny).
        Dx1 = self._forward_difference(self.nx, self.dx)
        Dy1 = self._forward_difference(self.ny, self.dy)
        self.Dx = np.kron(np.eye(2**self.ny), Dx1)           # x fast, row-major
        self.Dy = np.kron(Dy1, np.eye(2**self.nx))

        # Gauge (null-space) deflation vector: the constant field.
        N = 2**self.n
        self._const_vec = np.ones(N) / np.sqrt(N)

        # VQE acts on the realified operator → one ancilla qubit.
        self.n_vqe = self.n + 1

    # ──────────────────────────────────────────────────────────────────────────
    # Grid quantities and Stix coefficients
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def formulation(self):
        return 'extraordinary PEC tensor-flux cutoff (k_z=0)'

    def cost_function(self, *args, **kwargs):
        raise NotImplementedError('The inherited ordinary objective is not the X-mode tensor; use solve_xmode_vqe.')

    def optimize_mode(self, *args, **kwargs):
        raise NotImplementedError('Use solve_xmode_vqe for the nonlinear X-mode problem.')

    @staticmethod
    def _physical_indices(H, values):
        threshold = 64*np.finfo(float).eps*float(np.max(np.sum(np.abs(H),axis=1)))
        return np.flatnonzero(values > threshold)

    def _compute_wp2(self) -> np.ndarray:
        """ωp²(x,y) = qe²·Ne/(me·ε₀) at cell centres, flat row-major."""
        Nx, Ny = 2**self.nx, 2**self.ny
        pref = self.qe**2 / (self.me * self.eps0)
        wp2 = np.zeros((Ny, Nx))
        for j in range(Ny):
            y = (j + 0.5) * self.dy
            for i in range(Nx):
                x = (i + 0.5) * self.dx
                wp2[j, i] = pref * self.Ne_func_x(x, y)
        return wp2.flatten()

    def _forward_difference(self, n_qubits: int, step: float) -> np.ndarray:
        """1-D forward difference; the zeroed last row makes D̂†D̂ the Neumann
        Laplacian (identical to the parent's TE `_build_1d_matrix`)."""
        N = 2**n_qubits
        D = np.zeros((N, N))
        for i in range(N - 1):
            D[i, i] = -1.0
            D[i, i + 1] = 1.0
        return D / step

    def stix_SD(self, omega: float) -> Tuple[np.ndarray, np.ndarray]:
        """Stix S, D on the grid at frequency ω (uniform B₀ ⇒ scalar ωc)."""
        den = omega**2 - self.omega_c**2
        S = 1.0 - self.wp2_flat / den
        D = (self.omega_c / omega) * self.wp2_flat / den
        return S, D

    def tensor_A(self, omega: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pointwise entries of the rotated inverse dielectric A = rot(ε⊥⁻¹):
        A_xx = S/(S²−D²) and A_xy = i·D/(S²−D²)  (A_yy = A_xx, A_yx = −A_xy).

        NOTE: the original draft used A_xy = A_xx·(−i)(D + S·ω²/ωc), which is
        dimensionally inconsistent (mixes a dimensionless term with s⁻¹) and
        numerically dominates everything; the correct off-diagonal follows from
        inverting ε⊥ = [[S, −iD], [iD, S]].
        """
        S, D = self.stix_SD(omega)
        det = S * S - D * D
        return S / det, 1j * D / det

    def r_cutoff(self) -> float:
        """ω_R = ωc/2 + sqrt(ωc²/4 + ωp,max²): above it A(ω) ≻ 0 everywhere
        (the upper propagating branch of the X-mode)."""
        return 0.5 * self.omega_c + np.sqrt(0.25 * self.omega_c**2 + self.wp2_max)

    # ──────────────────────────────────────────────────────────────────────────
    # Operator construction
    # ──────────────────────────────────────────────────────────────────────────

    def build_H(self, omega: float) -> np.ndarray:
        """Dense Hermitian H(ω) = D̂†A(ω)D̂ (complex, 2^n × 2^n)."""
        A_xx, A_xy = self.tensor_A(omega)
        H = (self.Dx.T * A_xx) @ self.Dx + (self.Dx.T * A_xy) @ self.Dy \
          + (self.Dy.T * (-A_xy)) @ self.Dx + (self.Dy.T * A_xx) @ self.Dy
        return 0.5 * (H + H.conj().T)        # kill float round-off asymmetry

    @staticmethod
    def realify(H: np.ndarray) -> np.ndarray:
        """Real symmetric doubling [[Re H, −Im H], [Im H, Re H]]: same spectrum
        as the complex Hermitian H (each eigenvalue twice), reachable by the
        real-amplitude Ry+CX ansatz on one extra qubit."""
        Hr, Hi = np.real(H), np.imag(H)
        return np.block([[Hr, -Hi], [Hi, Hr]])

    def vacuum_reference_error(self) -> float:
        """max |H(ω) − M_dense| with the plasma switched off — should be ~1e-9.
        (H is ω-independent in vacuum; ω is a dummy argument here.)"""
        wp2_save = self.wp2_flat
        self.wp2_flat = np.zeros_like(wp2_save)
        H_vac = self.build_H(2.0 * self.r_cutoff() + 1.0)
        self.wp2_flat = wp2_save
        return float(np.abs(H_vac - self.M_dense).max())

    # ──────────────────────────────────────────────────────────────────────────
    # Classical solver (ground truth)
    # ──────────────────────────────────────────────────────────────────────────

    def _classical_spectrum(self, omega: float) -> Tuple[np.ndarray, np.ndarray]:
        """Upper-interval spectrum with a scale-aware numerical null filter."""
        H = self.build_H(omega)
        lam, V = np.linalg.eigh(H)
        keep = self._physical_indices(H, lam)
        return lam[keep], V[:, keep]

    def vacuum_cutoff_seed(self, k: int = 0) -> float:
        """ω of the k-th physical vacuum cutoff [rad/s] — lower bound for ω*."""
        Nx, Ny = 2**self.nx, 2**self.ny
        kt2 = sorted(4/self.dx**2*np.sin(m*np.pi/(2*Nx))**2
                     + 4/self.dy**2*np.sin(n*np.pi/(2*Ny))**2
                     for m in range(Nx) for n in range(Ny) if m or n)
        return self.c * np.sqrt(kt2[k])

    def solve_xmode(self, k: int = 0, tol: float = 1e-5, max_iter: int = 80,
                    verbose: bool = True) -> Tuple[float, np.ndarray, List[float]]:
        """
        Classical self-consistent solve of  H(ω)ψ = (ω²/c²)ψ  for mode k,
        by bisection on g(ω) = c·sqrt(λ_k(ω)) − ω over the upper branch.

        Returns (omega [rad/s], eigenvector ψ (complex, 2^n), omega_history).
        """
        if not self.plasma_enabled:
            lam, V = self._classical_spectrum(1.0)           # ω-independent
            omega = self.c * np.sqrt(lam[k])
            return omega, V[:, k], [omega]

        g = lambda w: self.c * np.sqrt(self._classical_spectrum(w)[0][k]) - w
        lo, hi, history = self._bracket(g, k, verbose)

        for it in range(max_iter):
            mid = 0.5 * (lo + hi)
            gm = g(mid)
            history.append(mid)
            if verbose:
                print(f"  iter {it:2d}: ω/2π = {mid/2/np.pi/1e9:9.5f} GHz "
                      f"(g = {gm:+.3e})")
            if gm > 0.0:
                lo = mid
            else:
                hi = mid
            if (hi - lo) / hi < tol:
                break

        omega = 0.5 * (lo + hi)
        lam, V = self._classical_spectrum(omega)
        return omega, V[:, k], history

    def _bracket(self, g: Callable[[float], float], k: int,
                 verbose: bool) -> Tuple[float, float, List[float]]:
        """Bracket the unique root of the monotone-decreasing g(ω).

        lo: just above ω_R, tightened to the vacuum cutoff (A ≽ 1 on the upper
        branch ⇒ λ_k(ω) ≥ λ_k^vac ⇒ g(c·√λ_k^vac) ≥ 0).
        hi: c·√λ_k(lo) — monotonicity gives g(hi) ≤ 0 immediately.
        """
        w_R = self.r_cutoff()
        lo = max(w_R * (1.0 + 1e-6), self.vacuum_cutoff_seed(k))
        g_lo = g(lo)
        if g_lo <= 0.0:
            raise RuntimeError(
                f"Mode k={k}: no sign-changing bracket established above the "
                f"R-cutoff (ω_R/2π = {w_R/2/np.pi/1e9:.3f} GHz). "
                f"This restricted upper-branch/stop band check does not rule "
                f"out modes in other frequency intervals.")
        hi = lo + g_lo                      # = c·√λ_k(lo)
        if verbose:
            print(f"  bracket: [{lo/2/np.pi/1e9:.4f}, {hi/2/np.pi/1e9:.4f}] GHz "
                  f"(ω_R/2π = {w_R/2/np.pi/1e9:.4f} GHz)")
        return lo, hi, [lo, hi]

    # ──────────────────────────────────────────────────────────────────────────
    # VQE solver
    # ──────────────────────────────────────────────────────────────────────────

    def _penalty_states(self, H: np.ndarray, k: int) -> List[np.ndarray]:
        """Deflation set in the REALIFIED space: both real copies of the gauge
        (constant) mode, plus both real copies of each lower eigenvector of
        H(ω) for k > 0 (same classical-deflation choice as the previous X-mode
        solver used for its excited modes)."""
        N = H.shape[0]
        zero = np.zeros(N)
        pen = [np.concatenate([self._const_vec, zero]),
               np.concatenate([zero, self._const_vec])]
        if k > 0:
            lam, V = np.linalg.eigh(H)
            keep = self._physical_indices(H, lam)
            for i in keep[:k]:
                v = V[:, i]
                pen.append(np.concatenate([np.real(v), np.imag(v)]))
                pen.append(np.concatenate([-np.imag(v), np.real(v)]))
        return [p / np.linalg.norm(p) for p in pen]

    def _vqe_operator(self, H):
        return self.realify(H)

    def _vqe_parameter_count(self, k):
        return self.n_vqe * self._effective_layers(k)

    def _vqe_state(self, params, k):
        return np.real(ansatz_statevector(params, self.n_vqe,
                                         self._effective_layers(k), self.ansatz_type))

    def _vqe_lambda(self, omega: float, k: int,
                    x0: Optional[np.ndarray] = None,
                    n_restarts: int = 1, maxiter: int = 300,
                    beta: Optional[float] = None,
                    rng: Optional[np.random.Generator] = None,
                    max_evaluations: Optional[int] = None
                    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        One frozen-frequency VQE using representation hooks and deflation.
        The default uses the doubled real matrix; subclasses may use complex
        states directly. Returns raw energy, parameters and representation state.
        max_evaluations optionally caps objective calls over all inner restarts;
        matrix assembly and final raw-energy/field diagnostics are separate work.
        """
        if self.simulation != 'statevector':
            raise NotImplementedError('Tensor X-mode VQE currently supports statevector simulation only.')
        if n_restarts < 1 or maxiter < 1:
            raise ValueError('Inner optimization budgets must be positive.')
        rng = rng or np.random.default_rng()
        H = self.build_H(omega)
        Hp = self._vqe_operator(H)
        pen = self._penalty_states(H, k)
        if beta is None:
            # Safe upper bound on λ_max (Gershgorin), so contamination of any
            # penalised state costs more than any spectral gap.
            beta = 2.0 * float(np.max(np.sum(np.abs(Hp), axis=1)))

        if not np.isfinite(beta) or beta <= 0:
            raise ValueError('Deflation penalty must be finite and positive.')
        n_params = self._vqe_parameter_count(k)

        def cost(p: np.ndarray) -> float:
            w = self._vqe_state(p, k)
            val = float(np.vdot(w, Hp @ w).real)
            for s in pen:
                val += beta * float(abs(np.vdot(s, w))**2)
            return val / max(beta, np.finfo(float).tiny)

        attempts = None
        if max_evaluations is not None:
            from .budgeted_optimization import budgeted_lbfgsb
            starts = [x0 if r == 0 and x0 is not None else
                      rng.uniform(-np.pi, np.pi, n_params) for r in range(n_restarts)]
            result = budgeted_lbfgsb(cost, starts, max_evaluations=max_evaluations,
                                     maxiter=maxiter)
            best_val, best_x, evaluations = result.fun, result.x, result.nfev
            attempts = result.attempts
        else:
            best_val, best_x = np.inf, None
            evaluations = 0
            for r in range(n_restarts):
                xi = x0 if (r == 0 and x0 is not None) \
                    else rng.uniform(-np.pi, np.pi, n_params)
                res = minimize(cost, xi, method='L-BFGS-B',
                               options={'maxiter': maxiter, 'ftol': 1e-13, 'gtol': 1e-9})
                evaluations += res.nfev
                if res.fun < best_val:
                    best_val, best_x = res.fun, res.x
        if best_x is None or not np.isfinite(best_val):
            raise RuntimeError('No finite frozen-frequency VQE result.')
        w = self._vqe_state(best_x, k)
        lam = float(np.vdot(w, Hp @ w).real)  # raw expectation, no penalty
        self.last_frozen_vqe_diagnostics = dict(nfev=evaluations, n_params=n_params,
            n_qubits=self.n_vqe, penalized_objective=float(best_val*beta),
            max_evaluations=max_evaluations, attempts=attempts)
        return lam, best_x, w

    def solve_xmode_vqe(self, k: int = 0, tol: float = 5e-4, max_iter: int = 25,
                        maxiter_inner: int = 300, n_restarts: int = 3,
                        seed: Optional[int] = None, verbose: bool = True,
                        residual_tol: float = 0.01, overlap_tol: float = 0.001,
                        max_evaluations_inner: Optional[int] = None
                        ) -> Tuple[float, np.ndarray, List[float], np.ndarray]:
        """
        Variational self-consistent X-mode solve: the same bisection as
        `solve_xmode`, with λ_k(ω) supplied by a frozen-ω VQE (warm-started
        across bisection steps).

        Returns (omega [rad/s], complex ψ (2^n), omega_history, params).
        Raises RuntimeError if bracket or final nonlinear eigenpair checks
        fail. ``last_xmode_diagnostics`` stores the final field diagnostics.
        Only the statevector backend is implemented. Small residuals do not
        certify a requested mode index or continuum accuracy. Optional
        max_evaluations_inner caps each frozen solve across its restarts,
        not the entire outer bisection or validation work.
        """
        if min(max_iter, maxiter_inner, n_restarts) < 1:
            raise ValueError('Optimization budgets must be positive.')
        if not (0 < tol < 1 and 0 < residual_tol < 1 and 0 < overlap_tol < 1):
            raise ValueError('Tolerances must be between zero and one.')
        rng = np.random.default_rng(seed)
        x_warm = [None]

        def finish(omega, wvec, history, params):
            psi = self._devectorise(wvec)
            diag = self.solution_diagnostics(omega, psi)
            diag['accepted'] = (np.isfinite(diag['relative_residual'])
                                and diag['relative_residual'] <= residual_tol
                                and diag['gauge_overlap'] <= overlap_tol)
            self.last_xmode_diagnostics = diag
            if not diag['accepted']:
                raise RuntimeError('X-mode failed final eigenpair validation: '
                                   f"relative residual={diag['relative_residual']:.3g}, "
                                   f"gauge overlap={diag['gauge_overlap']:.3g}. "
                                   'Increase inner budget or ansatz depth. Bracket width alone '
                                   'does not certify VQE accuracy.')
            return omega, psi, history, params

        def g(w: float) -> float:
            nr = n_restarts
            lam, x, _ = self._vqe_lambda(w, k, x0=x_warm[0], n_restarts=nr,
                                         maxiter=maxiter_inner, rng=rng,
                                         max_evaluations=max_evaluations_inner)
            x_warm[0] = x
            return self.c * np.sqrt(max(lam, 0.0)) - w

        if not self.plasma_enabled:
            lam, x, wvec = self._vqe_lambda(1.0, k, n_restarts=n_restarts,
                                            maxiter=maxiter_inner, rng=rng,
                                         max_evaluations=max_evaluations_inner)
            omega = self.c * np.sqrt(lam)
            return finish(omega, wvec, [omega], x)

        lo, hi, history = self._bracket(g, k, verbose)
        # Check the observed upper sign rather than assuming exact-eigenvalue
        # monotonicity also holds for the local VQE estimates.
        for _ in range(20):
            if g(hi) <= 0:
                break
            hi *= 2
        else:
            raise RuntimeError('Could not establish an observed VQE sign bracket.')
        history[1] = hi
        for it in range(max_iter):
            mid = 0.5 * (lo + hi)
            gm = g(mid)
            history.append(mid)
            if verbose:
                print(f"  iter {it:2d}: ω/2π = {mid/2/np.pi/1e9:9.5f} GHz "
                      f"(g = {gm:+.3e})")
            if gm > 0.0:
                lo = mid
            else:
                hi = mid
            if (hi - lo) / hi < tol:
                break

        if (hi - lo) / hi >= tol:
            raise RuntimeError('X-mode VQE bisection exhausted max_iter before bracket convergence.')
        omega = 0.5 * (lo + hi)
        lam, x, wvec = self._vqe_lambda(omega, k, x0=x_warm[0], n_restarts=n_restarts,
                                        maxiter=maxiter_inner, rng=rng,
                                         max_evaluations=max_evaluations_inner)
        return finish(omega, wvec, history, x)

    def solution_diagnostics(self, omega: float, psi: np.ndarray) -> dict:
        """Exact simulator diagnostics; no eigenvalue solve or mode-index certificate.

        The full nonlinear field residual is different from agreement of the
        scalar Rayleigh quotient with omega**2/c**2. Small residual alone also
        cannot distinguish a requested mode from another exact eigenmode.
        """
        psi = np.asarray(psi, dtype=complex)
        if psi.shape != (2**self.n,) or not np.all(np.isfinite(psi)):
            raise ValueError('Expected a finite physical complex statevector.')
        if not np.isfinite(omega) or omega <= 0 or np.linalg.norm(psi) == 0:
            raise ValueError('Frequency and state norm must be positive.')
        psi = psi / np.linalg.norm(psi)
        rhs = omega**2 / self.c**2
        hpsi = self.build_H(omega) @ psi
        rayleigh = float(np.vdot(psi, hpsi).real)
        return dict(omega=float(omega), raw_energy=rayleigh,
                    relative_residual=float(np.linalg.norm(hpsi-rhs*psi)/rhs),
                    rayleigh_selfconsistency=float(abs(rayleigh-rhs)/rhs),
                    gauge_overlap=float(abs(np.vdot(self._const_vec, psi))**2),
                    validation_backend='statevector')

    def _devectorise(self, w: np.ndarray) -> np.ndarray:
        """Realified 2N vector → complex ψ (2^n), normalised and phase-fixed."""
        N = 2**self.n
        psi = w[:N] + 1j * w[N:]
        psi /= np.linalg.norm(psi)
        psi *= np.exp(-1j * np.angle(psi[np.argmax(np.abs(psi))]))
        return psi

    # ──────────────────────────────────────────────────────────────────────────
    # Reporting and plots
    # ──────────────────────────────────────────────────────────────────────────

    def print_info(self):
        ghz = lambda w: w / (2 * np.pi) / 1e9
        print("=" * 60)
        print("  X-mode solver — full inverse-dielectric-tensor form")
        print("=" * 60)
        print(f"  Grid          : {2**self.nx} x {2**self.ny}  "
              f"({self.nx}+{self.ny} qubits; VQE uses {self.n_vqe})")
        print(f"  Waveguide     : Lx={self.Lx*1e3:.1f} mm, Ly={self.Ly*1e3:.1f} mm")
        print(f"  B₀            : {self.B0:.3f} T")
        print(f"  Plasma        : {'enabled' if self.plasma_enabled else 'vacuum'}")
        if self.plasma_enabled:
            print(f"  max ωp/2π     : {ghz(np.sqrt(self.wp2_max)):.3f} GHz")
        print(f"  ωc/2π         : {ghz(self.omega_c):.3f} GHz")
        print(f"  ω_R/2π        : {ghz(self.r_cutoff()):.3f} GHz  "
              f"(upper branch begins here)")
        print("=" * 60)

    def mode_summary(self, k: int, omega_vqe: float,
                     omega_classical: float) -> float:
        """Print the VQE-vs-classical comparison; returns the relative error."""
        ghz = 2 * np.pi * 1e9
        rel = abs(omega_vqe - omega_classical) / abs(omega_classical)
        print(f"\nMode {k}:")
        print(f"  classical ω/2π : {omega_classical/ghz:.6f} GHz")
        print(f"  VQE       ω/2π : {omega_vqe/ghz:.6f} GHz")
        print(f"  vacuum    ω/2π : {self.vacuum_cutoff_seed(k)/ghz:.6f} GHz")
        print(f"  rel. error     : {rel*100:.4f} %")
        return rel

    def plot_field(self, psi: np.ndarray, omega: float, k: int,
                   path: Optional[str] = None):
        """|ψ| and Re ψ of a solved mode."""
        field = psi.reshape(2**self.ny, 2**self.nx)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ext = [0, self.Lx * 1e3, 0, self.Ly * 1e3]
        for ax, dat, ttl, cm in ((axes[0], np.abs(field), '|ψ|', 'jet'),
                                 (axes[1], np.real(field), 'Re ψ', 'bwr')):
            im = ax.imshow(dat, cmap=cm, origin='lower', extent=ext,
                           interpolation='antialiased')
            ax.set_title(ttl)
            ax.set_xlabel('x [mm]')
            ax.set_ylabel('y [mm]')
            plt.colorbar(im, ax=ax)
        fig.suptitle(f'X-mode {k}   ω/2π = {omega/2/np.pi/1e9:.4f} GHz')
        plt.tight_layout()
        if path is not None:
            plt.savefig(path)
        else:
            plt.show()
