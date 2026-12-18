"""Generate the tutorial notebooks 01-04.

    python scripts/_gen_tutorial_notebooks.py           # write the ones that do not exist
    python scripts/_gen_tutorial_notebooks.py --force   # overwrite, discarding outputs

Then execute each one in place:

    python scripts/_run_notebook.py notebooks/01_vacuum_modes.ipynb

The notebooks are small, fast versions of what the repository does at scale:
an 8 x 4 grid (5 qubits, 6 for the X mode), shallow circuits, a few minutes
each. Every number they print is checked against the exact eigenpairs of the
same discrete operator.
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

SETUP = r'''from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.constants import c, e, m_e, epsilon_0

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / 'src/coldplasma_vqe_waveguide.py').exists())
sys.path.insert(0, str(ROOT))
%s
plt.rcParams.update({'figure.dpi': 110})
pd.set_option('display.float_format', lambda v: f'{v:.6g}')

LX, LY = 0.015, 0.010     # guide cross-section: 15 mm x 10 mm
NX, NY = 3, 2             # 2^3 x 2^2 = 8 x 4 cells -> 5 qubits
GHZ = 1e9
EXTENT = [0, LX * 1e3, 0, LY * 1e3]


def to_grid(psi):
    """Grid amplitudes -> (rows = y, columns = x) array, as the solver orders them."""
    return np.asarray(psi).reshape(2**NY, 2**NX)


def align(psi, ref):
    """Remove the global phase (or sign) of psi relative to ref."""
    ov = np.vdot(ref, psi)
    return psi * np.conj(ov) / abs(ov)
'''


def notebook(cells):
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}})
    nbf.validate(nb)
    return nb


def build(spec):
    return notebook([nbf.v4.new_markdown_cell(s[3:]) if s.startswith('MD:')
                     else nbf.v4.new_code_cell(s) for s in spec])


# ───────────────────────────────────────────────────────────────── 01 vacuum
NB01 = [
r'''MD:# 01 — Vacuum modes: the discrete operator and the solver

The smallest complete use of the solver: the cutoff modes of an empty
15 × 10 mm rectangular guide with perfectly conducting walls.

What this notebook shows:

1. how the transverse Helmholtz problem becomes a matrix on `nx + ny` qubits;
2. the classical reference the solver is checked against — the exact eigenpairs
   of **that same matrix** — and how it relates to the continuum modes;
3. one VQE solve with the base class `WaveguideModeVQA`, step by step;
4. the same solves with the adjoint-gradient subclass used for all recorded runs,
   and how to check which mode a VQE state really is.

Runs in under a minute.''',
SETUP % '''from src import WaveguideModeVQA, omode_operator
from scripts.plasma_sweep_statevector import DenseOrdinarySweepVQA''',
r'''MD:## 1. The operator

The transverse field is sampled at the centres of a `2^nx × 2^ny` grid, and the
grid amplitudes are the amplitudes of an `(nx + ny)`-qubit state. The operator
is the five-point finite-difference Laplacian, `M = −∂xx − ∂yy`.

The wall condition is built into the 1-D stencil. The interior diagonal is `2`;
in a cell touching a wall it becomes `2 − b`, with `b = +1` for TM (Dirichlet,
`E_z = 0` on the wall → corner `3`) and `b = −1` for TE (Neumann,
`∂H_z/∂n = 0` → corner `1`). There are no ghost points and no penalty terms.''',
r'''tm = WaveguideModeVQA(NX, NY, n_layers=4, mode_type='TM', Lx=LX, Ly=LY)
te = WaveguideModeVQA(NX, NY, n_layers=4, mode_type='TE', Lx=LX, Ly=LY)
print(f'grid {2**NX} x {2**NY} cells, {tm.n} qubits, operator {tm.M_dense.shape}')
print(f'symmetric: {np.allclose(tm.M_dense, tm.M_dense.T)}')

# Read the x-stencil diagonal back from the matrix, in units of 1/dx^2.
# Cell (ix, iy) is row iy * 2^NX + ix.
for name, s in [('TM', tm), ('TE', te)]:
    M = s.M_dense
    wall = (M[1 * 2**NX + 0, 1 * 2**NX + 0] - 2 / s.dy**2) * s.dx**2   # ix = 0 touches the wall
    inner = (M[1 * 2**NX + 3, 1 * 2**NX + 3] - 2 / s.dy**2) * s.dx**2  # ix = 3 is interior
    print(f'{name}: x-stencil diagonal = {inner:.0f} inside, {wall:.0f} at the wall')

fig, ax = plt.subplots(figsize=(3.4, 3.4))
ax.spy(tm.M_dense, markersize=3)
ax.set_title('Nonzeros of M (TM)', fontsize=10)
plt.show()''',
r'''MD:On a quantum computer the solver never builds this matrix. It writes `M` as
Pauli terms plus cyclic-shift unitaries for the off-diagonal stencil entries
(`H_ops`), and measures each term. The dense matrix `M_dense` exists only as the
**reference**: every VQE result below is checked against its exact eigenpairs.''',
r'''MD:## 2. The classical reference, and how it relates to the continuum

The exact eigenpairs of `M_dense` are what the VQE is asked to reproduce. They
differ from the continuum modes, `f_mn = (c/2)·√((m/Lx)² + (n/Ly)²)`, by the
*discretisation* error of the grid — a separate quantity that no variational
solver can remove.

TE has one extra eigenvalue, `λ = 0`: the constant field, which is not a
waveguide mode. The solver skips it.''',
r'''def continuum(mode_type, n):
    lo = 1 if mode_type == 'TM' else 0
    f = sorted(c / 2 * np.hypot(m / LX, q / LY)
               for m in range(lo, 6) for q in range(lo, 6) if m + q > 0)
    return np.array(f[:n])

lam_tm, vec_tm = np.linalg.eigh(tm.M_dense)
lam_te, vec_te = np.linalg.eigh(te.M_dense)
print(f'lowest TE eigenvalue: {lam_te[0]:.1e}  (the constant field)')
lam_te, vec_te = lam_te[1:], vec_te[:, 1:]        # drop it

freq = lambda lam: c * np.sqrt(lam) / (2 * np.pi)
pd.DataFrame({
    'TM discrete (GHz)': freq(lam_tm[:4]) / GHZ,
    'TM continuum (GHz)': continuum('TM', 4) / GHZ,
    'TE discrete (GHz)': freq(lam_te[:4]) / GHZ,
    'TE continuum (GHz)': continuum('TE', 4) / GHZ,
}, index=pd.Index(range(4), name='k'))''',
r'''MD:The discretisation error shrinks as the grid is refined. The sparse
`omode_operator` builds the same matrix without any circuit machinery, so it
reaches grids far beyond what a dense matrix or a simulated circuit allows:''',
r'''from scipy.sparse.linalg import eigsh

f11 = continuum('TM', 1)[0]
rows = []
for nx in range(2, 9):
    M = omode_operator(nx, nx - 1, Lx=LX, Ly=LY)
    lam = eigsh(M, k=1, sigma=0, which='LM')[0][0]
    rows.append({'grid': f'{2**nx} x {2**(nx - 1)}', 'qubits': 2 * nx - 1,
                 'TM11 (GHz)': freq(lam) / GHZ,
                 'error vs continuum (%)': 100 * (freq(lam) - f11) / f11})
grid = pd.DataFrame(rows)
order = np.log2(grid['error vs continuum (%)'].values[:-1] / grid['error vs continuum (%)'].values[1:])
print('observed order of convergence:', np.round(order, 2))
grid''',
r'''MD:## 3. One VQE solve with the base class

`WaveguideModeVQA.optimize_mode(k)`:

* builds a hardware-efficient circuit: one `Ry` per qubit per layer, then a
  linear chain of `CX` gates (`ansatz_type='HEA'`). Mode `k` gets
  `n_layers + k · extra_layers_per_mode` layers;
* evaluates the energy `⟨ψ(θ)|M|ψ(θ)⟩` with Qiskit's `StatevectorEstimator`,
  plus a deflation penalty that pushes `ψ` away from the modes already found;
* minimises it with L-BFGS-B from a random start (finite-difference gradients);
* **validates** the result against the dense operator: the relative residual
  `‖Mψ − λψ‖ / λ` must be below `residual_tol`, and the overlap with every
  stored lower mode below `overlap_tol`. A failed attempt is retried from a new
  random start; if all `max_attempts` fail it raises `RuntimeError`.

It returns the raw energy (re-evaluated without the penalty), the angles and
the history of the penalised objective. This takes about fifteen seconds; the
same solve on the paper's 16 × 8 grid takes far longer, which is why the next
section switches class:''',
r'''t0 = time.time()
lam0, params0, history0 = tm.optimize_mode(0, seed=10, verbose=False)
print(f'{time.time() - t0:.0f} s')

f_vqe, f_ref = freq(lam0), freq(lam_tm[0])
print(f'VQE {f_vqe / GHZ:.6f} GHz   discrete reference {f_ref / GHZ:.6f} GHz   '
      f'error {abs(f_vqe - f_ref) / f_ref:.1e}')
pd.DataFrame(tm.last_optimization_diagnostics)[
    ['attempt', 'accepted', 'energy', 'relative_residual', 'overlap_bounds']]''',
r'''fig, ax = plt.subplots(figsize=(6, 3))
ax.semilogy(np.abs(np.array(history0) - lam_tm[0]) / lam_tm[0])
ax.set(xlabel='objective evaluation', ylabel='|E − λ₀| / λ₀', title='TM mode 0, base class')
plt.show()''',
r'''MD:## 4. The production solver: same problem, exact gradients

`scripts/plasma_sweep_statevector.py` defines `DenseOrdinarySweepVQA`, the class
every recorded O-mode run used. It inherits the operator, the circuit, the
deflation and the validation unchanged, and replaces only the gradient:
analytic adjoint derivatives of the statevector instead of finite differences.
That is a speed-up of the *simulation*, not a statement about measurement cost
on hardware.

Three TM and three TE modes. The last column checks which exact eigenvector each
VQE state actually is. Modes are found in order `k = 0, 1, 2` only if each
optimisation lands in the right basin, and that is **not guaranteed**: with four
layers for TE, two of three tested seeds return modes 1 and 2 swapped, each a
clean eigenvector. Five layers are used for TE here; notebook 02 looks at this
failure directly.''',
r'''def solve(cls, mode_type, n_modes=3, n_layers=4, seed=20, **kw):
    s = cls(NX, NY, n_layers, mode_type=mode_type, Lx=LX, Ly=LY, **kw)
    lam_ref, vec_ref = np.linalg.eigh(s.M_dense)
    if mode_type == 'TE':
        lam_ref, vec_ref = lam_ref[1:], vec_ref[:, 1:]
    rows = []
    for k in range(n_modes):
        t0 = time.time()
        lam, _, _ = s.optimize_mode(k, seed=seed + k, verbose=False)
        d = [d for d in s.last_optimization_diagnostics if d['accepted']][-1]
        rows.append({'mode': f'{mode_type} {k}', 'layers': n_layers + k * s.extra_layers_per_mode,
                     'VQE (GHz)': freq(lam) / GHZ, 'reference (GHz)': freq(lam_ref[k]) / GHZ,
                     'frequency error': abs(freq(lam) - freq(lam_ref[k])) / freq(lam_ref[k]),
                     'field residual': d['relative_residual'],
                     'exact mode it matches': int(np.argmin(np.abs(lam_ref[:6] - lam))),
                     'attempts': d['attempt'], 'seconds': time.time() - t0})
    return s, vec_ref, pd.DataFrame(rows)

s_tm, ref_tm, table_tm = solve(DenseOrdinarySweepVQA, 'TM', n_layers=4)
s_te, ref_te, table_te = solve(DenseOrdinarySweepVQA, 'TE', n_layers=5)
pd.concat([table_tm, table_te], ignore_index=True)''',
r'''MD:The frequency error is many orders of magnitude below the field residual. That
is not a contradiction: for a normalised trial state with error `ε`, the energy
error is of order `ε²` (the Rayleigh quotient is stationary at an eigenvector),
and `f ∝ √λ` halves it again. **Report both numbers** — a small frequency error
alone says little about the field.''',
r'''fig, axes = plt.subplots(2, 3, figsize=(11, 4.6), constrained_layout=True)
for row, (name, s, ref) in enumerate([('TM', s_tm, ref_tm), ('TE', s_te, ref_te)]):
    for k in range(3):
        psi = align(np.real(s.optimized_states[k]), ref[:, k])
        ax = axes[row, k]
        im = ax.imshow(to_grid(psi), origin='lower', extent=EXTENT, cmap='RdBu_r',
                       vmin=-abs(psi).max(), vmax=abs(psi).max())
        err = np.abs(psi - ref[:, k]).max()
        ax.set_title(f'{name} mode {k}: VQE field\nmax |VQE − exact| = {err:.1e}', fontsize=9)
        ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
fig.colorbar(im, ax=axes, shrink=0.8, label='grid amplitude')
plt.show()''',
r'''MD:**Next:** `02_ordinary_modes.ipynb` adds a cold plasma, which turns the operator
into `M + diag(ωp²/c²)`.''',
]

# ───────────────────────────────────────────────────────────────── 02 ordinary
NB02 = [
r'''MD:# 02 — Ordinary modes: a cold plasma as a diagonal shift

For the ordinary (O) polarisation, with the electric field along the static
magnetic field, a cold plasma enters the cutoff problem as a potential:

$$\Big(-\partial_{xx}-\partial_{yy}+\frac{\omega_p^2(x,y)}{c^2}\Big)E_z=\frac{\omega^2}{c^2}E_z,
\qquad \omega_p^2=\frac{N_e e^2}{\varepsilon_0 m_e}.$$

On the grid this is the vacuum operator plus a **diagonal** matrix, so the
circuit, the qubit count and the solver are unchanged.

1. A uniform plasma: an exact shift, `f² = f_vac² + f_p²`.
2. A Gaussian plasma at the paper's highest density, and a converged-but-wrong
   solve that shows why a small residual is not enough.
3. A solve the circuit cannot represent, and how the solver refuses it.
4. A density sweep: classical curves with VQE points.
5. Discretisation error versus VQE error.

Runs in about a minute.''',
SETUP % '''from src import omode_operator
from scripts.plasma_sweep_statevector import DenseOrdinarySweepVQA

freq = lambda lam: c * np.sqrt(lam) / (2 * np.pi)
plasma_freq = lambda ne: np.sqrt(ne * e**2 / (epsilon_0 * m_e)) / (2 * np.pi)''',
r'''MD:## 1. Uniform plasma

A constant `ωp²/c²` shifts every eigenvalue by the same amount and leaves the
eigenvectors unchanged. The frequencies must satisfy `f² = f_vac² + f_p²` exactly:''',
r'''NE = 1e18
vac = DenseOrdinarySweepVQA(NX, NY, 4, mode_type='TM', Lx=LX, Ly=LY)
uni = DenseOrdinarySweepVQA(NX, NY, 4, mode_type='TM', Lx=LX, Ly=LY, plasma_density=NE)
f_vac = freq(np.linalg.eigvalsh(vac.M_dense)[:3])
f_uni = freq(np.linalg.eigvalsh(uni.M_dense)[:3])
fp = plasma_freq(NE)
print(f'plasma frequency f_p = {fp / GHZ:.4f} GHz')
pd.DataFrame({'vacuum (GHz)': f_vac / GHZ, 'plasma (GHz)': f_uni / GHZ,
              'sqrt(f_vac^2 + f_p^2) (GHz)': np.sqrt(f_vac**2 + fp**2) / GHZ},
             index=pd.Index(range(3), name='k'))''',
r'''lam, params, _ = uni.optimize_mode(0, seed=1, verbose=False)
print(f'VQE, uniform plasma, mode 0: {freq(lam) / GHZ:.6f} GHz '
      f'(reference {f_uni[0] / GHZ:.6f} GHz)')''',
r'''MD:## 2. Gaussian plasma

A density peaked at the centre of the guide,
`N_e = N_0 exp(−(x − Lx/2)²/2σx² − (y − Ly/2)²/2σy²)` with `σ = L/4` and the
paper's highest peak density, `N_0 = 9 × 10¹⁸ m⁻³`. The solver takes the
profile as a function `Ne_func(x, y)` in m⁻³ and samples it at the cell centres.

The sparse `omode_operator` builds the same matrix independently of the solver,
which is a useful check that both describe the same problem:''',
r'''N0 = 9e18

def gaussian(n0):
    return lambda x, y: n0 * np.exp(-((x - LX / 2)**2 / (2 * (LX / 4)**2)
                                      + (y - LY / 2)**2 / (2 * (LY / 4)**2)))

probe = DenseOrdinarySweepVQA(NX, NY, 4, mode_type='TM', Lx=LX, Ly=LY, Ne_func=gaussian(N0))
diff = np.abs(omode_operator(NX, NY, Lx=LX, Ly=LY, Ne_func=gaussian(N0)).toarray() - probe.M_dense).max()
print(f'max |sparse − solver operator| / max |M| = {diff / np.abs(probe.M_dense).max():.1e}')

lam_ref, vec_ref = np.linalg.eigh(probe.M_dense)
ne_grid = probe.plasma_potential_flat * c**2 * epsilon_0 * m_e / e**2
fig, ax = plt.subplots(figsize=(4.6, 2.6))
im = ax.imshow(to_grid(ne_grid) / 1e18, origin='lower', extent=EXTENT, cmap='magma')
fig.colorbar(im, label='N_e sampled on the grid (10¹⁸ m⁻³)')
ax.set(xlabel='x (mm)', ylabel='y (mm)')
plt.show()
print('reference frequencies (GHz):', np.round(freq(lam_ref[:3]) / GHZ, 6))''',
r'''MD:### A converged solve of the wrong mode

With four layers and these seeds, the solver returns mode 0 with a field
residual near 10⁻⁶ — and a frequency 11 % too high. Both statements are true:
the circuit found an **exact eigenvector of a different mode**. The residual test
checks that `ψ` is *an* eigenvector; it cannot tell *which* one. That is why the
recorded runs also compare each accepted state with the reference spectrum, and
why depth matters: with six layers the same seeds find the right modes.''',
r'''def solve_gaussian(n_layers, n_modes=3, seed=200):
    s = DenseOrdinarySweepVQA(NX, NY, n_layers, mode_type='TM', Lx=LX, Ly=LY, Ne_func=gaussian(N0))
    rows = []
    for k in range(n_modes):
        lam, _, _ = s.optimize_mode(k, seed=seed + k, residual_tol=0.01, verbose=False)
        d = [d for d in s.last_optimization_diagnostics if d['accepted']][-1]
        overlaps = np.abs(vec_ref[:, :5].T @ np.real(s.optimized_states[k]))**2
        rows.append({'layers': n_layers + k, 'k': k, 'VQE (GHz)': freq(lam) / GHZ,
                     'reference k (GHz)': freq(lam_ref[k]) / GHZ,
                     'frequency error': abs(freq(lam) - freq(lam_ref[k])) / freq(lam_ref[k]),
                     'field residual': d['relative_residual'],
                     'closest exact mode': int(np.argmax(overlaps)),
                     'overlap with it': overlaps.max()})
    return s, pd.DataFrame(rows)

_, shallow = solve_gaussian(4)
deep_solver, deep = solve_gaussian(6)
pd.concat([shallow, deep], keys=['4 base layers', '6 base layers'])''',
r'''fig, axes = plt.subplots(1, 3, figsize=(11, 2.6), constrained_layout=True)
for k, ax in enumerate(axes):
    psi = align(np.real(deep_solver.optimized_states[k]), vec_ref[:, k])
    im = ax.imshow(to_grid(psi), origin='lower', extent=EXTENT, cmap='RdBu_r',
                   vmin=-abs(psi).max(), vmax=abs(psi).max())
    ax.contour(to_grid(ne_grid), levels=[N0 / 4, N0 / 2], colors='k', linewidths=0.6,
               extent=EXTENT, origin='lower')
    ax.set_title(f'mode {k}, VQE (contours: N_e = N0/4, N0/2)', fontsize=9)
    ax.set_xlabel('x (mm)')
plt.show()''',
r'''MD:## 3. What a rejected solve looks like

A single layer cannot represent the Gaussian-plasma modes. The solver does not
return a bad number: each attempt is rejected on its residual (the default
`residual_tol` is 5 %), and after `max_attempts` it raises `RuntimeError`. The
diagnostics keep a record of every rejected attempt.

(In vacuum a single layer can be enough to hit an exact eigenvector — of
*some* mode. The vacuum operator is separable, and simple product states are
among its eigenvectors.)''',
r'''one_layer = DenseOrdinarySweepVQA(NX, NY, 1, mode_type='TM', Lx=LX, Ly=LY, Ne_func=gaussian(N0))
try:
    one_layer.optimize_mode(0, seed=1, max_attempts=3, verbose=False)
except RuntimeError as err:
    print('RuntimeError:', err)
pd.DataFrame(one_layer.last_optimization_diagnostics)[['attempt', 'accepted', 'energy', 'relative_residual']]''',
r'''MD:## 4. Density sweep

Classical curves for the three lowest modes from vacuum to `N_0 = 9 × 10¹⁸ m⁻³`,
with VQE points at three densities (six base layers, the depth that worked
above). Each point is a fresh solver; modes are solved in order `k = 0, 1, 2`.''',
r'''densities = np.linspace(0, N0, 31)
curves = np.array([freq(np.linalg.eigvalsh(
    omode_operator(NX, NY, Lx=LX, Ly=LY, Ne_func=gaussian(n0)).toarray())[:3]) for n0 in densities])

points = []
for n0 in [0.0, N0 / 2, N0]:
    s = DenseOrdinarySweepVQA(NX, NY, 6, mode_type='TM', Lx=LX, Ly=LY, Ne_func=gaussian(n0))
    for k in range(3):
        lam, _, _ = s.optimize_mode(k, seed=300 + k, residual_tol=0.01, verbose=False)
        points.append((n0, k, freq(lam)))

fig, ax = plt.subplots(figsize=(6, 3.6))
for k in range(3):
    ax.plot(densities / 1e18, curves[:, k] / GHZ, label=f'mode {k} (dense reference)')
for n0, k, f in points:
    ax.plot(n0 / 1e18, f / GHZ, 'ko', ms=4)
ax.plot([], [], 'ko', ms=4, label='VQE')
ax.set(xlabel='peak density N0 (10¹⁸ m⁻³)', ylabel='cutoff frequency (GHz)')
ax.legend(fontsize=8)
plt.show()''',
r'''MD:## 5. VQE error versus discretisation error

The VQE is checked against the 8 × 4 matrix. How far is that matrix from the
continuum? The sparse operator solves the same Gaussian problem on a 256 × 128
grid in a second or two:''',
r'''from scipy.sparse.linalg import eigsh

fine = np.sort(freq(eigsh(omode_operator(8, 7, Lx=LX, Ly=LY, Ne_func=gaussian(N0)),
                          k=3, sigma=0, which='LM')[0]))
d = deep.set_index('k')
pd.DataFrame({'VQE, 8x4 (GHz)': d['VQE (GHz)'],
              'exact, 8x4 (GHz)': d['reference k (GHz)'],
              'exact, 256x128 (GHz)': fine / GHZ,
              'VQE error vs 8x4': d['frequency error'],
              'grid error, 8x4 vs 256x128': np.abs(d['reference k (GHz)'] - fine / GHZ) / (fine / GHZ)})''',
r'''MD:The grid error is far larger than the VQE error. The two are separate
quantities: the VQE solves the discrete problem it is given, and only a finer
grid — more qubits — reduces the grid error. `paper/vqe_grids/` measures both
across grid sizes.

**Next:** `03_extraordinary_modes.ipynb`, where the plasma response becomes a
frequency-dependent tensor.''',
]

# ──────────────────────────────────────────────────────────── 03 extraordinary
NB03 = [
r'''MD:# 03 — Extraordinary modes: a tensor operator solved self-consistently

For the extraordinary (X) polarisation, with the electric field perpendicular to
an axial magnetic field `B0`, the plasma acts through the inverse dielectric
tensor. For `H_z` at `k_z = 0`:

$$-\nabla\cdot\big(A(\omega)\,\nabla H_z\big)=\frac{\omega^2}{c^2}H_z,\qquad
A=\begin{pmatrix}A_{xx}&A_{xy}\\-A_{xy}&A_{xx}\end{pmatrix},\quad
A_{xx}=\frac{S}{S^2-D^2},\ A_{xy}=\frac{iD}{S^2-D^2},$$

with the Stix parameters `S` and `D`. Three things change with respect to the
O mode:

* the operator `H(ω)` is **complex Hermitian** — `A_xy` is imaginary;
* it depends on the frequency it is meant to find, so the eigenvalue problem is
  **nonlinear** in `ω`;
* the wall condition is the tensor flux `n · A∇H_z = 0`, not plain Neumann.

`XModeTensorVQA` handles the first by *realification* (one extra qubit), and the
second by bisection on `g_k(ω) = c·√λ_k(ω) − ω`, with one eigenvalue solve per
step.

Runs in about four minutes: the paper's `B0 = 0.1 T`, Gaussian
`N0 = 10¹⁷ m⁻³`, on an 8 × 4 grid (6 qubits with the ancilla).''',
SETUP % '''from src import XModeTensorVQA
from scripts.plasma_sweep_statevector import AdjointXSweepVQA''',
r'''MD:## 1. The plasma response

`stix_SD(ω)` gives `S` and `D` on the grid. Above the R cutoff
`ω_R = ω_c/2 + √(ω_c²/4 + ω_p,max²)`, `A(ω)` is positive definite everywhere and
the X modes form an upper branch that the bisection can bracket.''',
r'''B0, N0 = 0.1, 1e17
gaussian = lambda x, y: N0 * np.exp(-((x - LX / 2)**2 / (2 * (LX / 4)**2)
                                      + (y - LY / 2)**2 / (2 * (LY / 4)**2)))
x = AdjointXSweepVQA(NX, NY, B0=B0, Ne_func=gaussian, n_layers=8, Lx=LX, Ly=LY)

f_c = x.omega_c / (2 * np.pi)
f_R = x.r_cutoff() / (2 * np.pi)
print(f'electron cyclotron f_c = {f_c / GHZ:.3f} GHz,  R cutoff f_R = {f_R / GHZ:.3f} GHz')
print(f'qubits: {x.nx + x.ny} for the grid + 1 ancilla')

centre = int(np.argmax(x.wp2_flat))
fs = np.linspace(0.3, 25, 600) * GHZ
fs = fs[np.abs(fs - f_c) > 0.05 * GHZ]
S, D = np.array([[v[centre] for v in x.stix_SD(2 * np.pi * f)] for f in fs]).T
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(fs / GHZ, S, label='S'); ax.plot(fs / GHZ, D, label='D')
ax.axvline(f_c / GHZ, color='gray', ls=':', label='f_c')
ax.axvline(f_R / GHZ, color='k', ls='--', label='f_R')
ax.set(ylim=(-3, 3), xlabel='f (GHz)', title='Stix parameters at the density peak')
ax.legend(fontsize=8)
plt.show()''',
r'''MD:## 2. Three checks on the operator

* With the plasma switched off, `H(ω)` must reduce to the TE (Neumann) vacuum
  operator of notebook 01.
* `H(ω)` is Hermitian, with a genuinely imaginary part: **taking `np.real(H)`
  would change the physics.**
* Realification, `[[Re H, −Im H], [Im H, Re H]]`, is real symmetric and has the
  same spectrum, each eigenvalue twice. A real-amplitude `Ry + CX` circuit on one
  extra qubit can therefore represent it.''',
r'''omega = 2 * np.pi * 12 * GHZ
H = x.build_H(omega)
R = x.realify(H)
lam_H = np.linalg.eigvalsh(H)
lam_R = np.linalg.eigvalsh(R)
print(f'vacuum limit, max |H − M_TE|:   {x.vacuum_reference_error():.1e}')
print(f'Hermitian, max |H − H^†|:       {np.abs(H - H.conj().T).max():.1e}')
print(f'largest imaginary entry:        {np.abs(H.imag).max():.3e}  (largest entry {np.abs(H).max():.3e})')
print(f'realified spectrum = doubled:   {np.allclose(np.sort(np.repeat(lam_H, 2)), lam_R)}')''',
r'''MD:## 3. The nonlinear eigenproblem

A mode is a frequency at which `ω²/c²` is an eigenvalue of `H(ω)`. Plotting
`c·√λ_k(ω)` for the lowest eigenvalues against `ω` itself, the modes are where
the curves cross the diagonal. `solve_xmode(k)` finds them by bisection with
dense eigenvalues — this is the classical reference.''',
r'''refs = [x.solve_xmode(k, tol=1e-9, verbose=False) for k in range(3)]
f_ref = np.array([w for w, _, _ in refs]) / (2 * np.pi)

fs = np.linspace(f_R * 1.01, 22 * GHZ, 160)
branches = np.array([c * np.sqrt(np.clip(np.linalg.eigvalsh(x.build_H(2 * np.pi * f))[:5], 0, None))
                     / (2 * np.pi) for f in fs])
fig, ax = plt.subplots(figsize=(5.4, 4))
ax.plot(fs / GHZ, branches / GHZ, color='C0', lw=1)
ax.plot(fs / GHZ, fs / GHZ, 'k--', lw=1, label='c√λ = ω')
ax.plot(f_ref / GHZ, f_ref / GHZ, 'ro', label='solve_xmode')
ax.set(xlabel='trial frequency (GHz)', ylabel='c√λ_k(ω) / 2π  (GHz)', ylim=(fs[0] / GHZ, 25))
ax.legend(fontsize=8)
plt.show()
print('reference X frequencies (GHz):', np.round(f_ref / GHZ, 6))

# What np.real(H) would do: at each mode's own frequency, the nearest eigenvalue of
# H and of Re H, converted to a frequency.
for k, f in enumerate(f_ref):
    target = (2 * np.pi * f / c)**2
    Hk = x.build_H(2 * np.pi * f)
    near = lambda w: w[np.argmin(np.abs(w - target))]
    f_full = c * np.sqrt(near(np.linalg.eigvalsh(Hk))) / (2 * np.pi)
    f_real = c * np.sqrt(near(np.linalg.eigvalsh(Hk.real))) / (2 * np.pi)
    print(f'mode {k}: dropping Im H moves c√λ/2π by {abs(f_real - f_full) / f_full:.1e} (relative)')''',
r'''MD:## 4. The variational solve

`solve_xmode_vqe(k)` runs the same bisection, but `λ_k(ω)` at each trial
frequency comes from a VQE on the realified operator, warm-started from the
previous step. The final pair `(ω, ψ)` must pass its own validation (field
residual of the nonlinear eigenpair below 1 %, and no overlap with the gauge
mode) or the call raises `RuntimeError`.

`AdjointXSweepVQA` is the class the recorded X runs used: the base class with
exact adjoint gradients for the inner solve. `tol` is the relative width of the
final frequency bracket; the X-mode rows of the paper's mode table used `1e-7`.

**Disclosure.** For `k > 0` the solver deflates against the **exact** lower
eigenvectors of `H(ω)`, recomputed at every trial frequency. That is classical
help, and any result for excited X modes built on it should say so.''',
r'''rows, states = [], []
for k in range(3):
    t0 = time.time()
    w, psi, history, params = x.solve_xmode_vqe(k, tol=1e-7, seed=100 + k, verbose=False)
    d = x.last_xmode_diagnostics
    f = w / (2 * np.pi)
    states.append((psi, refs[k][1], history))
    rows.append({'k': k, 'layers': 8 + k, 'VQE (GHz)': f / GHZ, 'reference (GHz)': f_ref[k] / GHZ,
                 'frequency error': abs(f - f_ref[k]) / f_ref[k],
                 'field residual': d['relative_residual'], 'gauge overlap': d['gauge_overlap'],
                 'bisection steps': len(history), 'seconds': time.time() - t0})
pd.DataFrame(rows).set_index('k')''',
r'''psi0, ref0, history0 = states[0]
fig, ax = plt.subplots(figsize=(6, 3))
ax.semilogy(np.abs(np.array(history0) / (2 * np.pi) - f_ref[0]) / f_ref[0], 'o-', ms=3)
ax.set(xlabel='bisection step', ylabel='|f − f_ref| / f_ref', title='Mode 0: outer frequency iteration')
plt.show()''',
r'''fig, axes = plt.subplots(2, 3, figsize=(11, 4.4), constrained_layout=True)
for k, (psi, ref, _) in enumerate(states):
    psi = align(psi, ref)
    psi = psi * np.exp(-1j * np.angle(psi[np.argmax(np.abs(psi))]))   # largest entry real
    print(f'mode {k}: |Im H_z| / |H_z| = {np.linalg.norm(psi.imag) / np.linalg.norm(psi):.1e}')
    for row, (z, title) in enumerate([(psi.real, 'Re H_z'), (psi.imag, 'Im H_z')]):
        ax = axes[row, k]
        m = np.abs(z).max()
        im = ax.imshow(to_grid(z), origin='lower', extent=EXTENT, cmap='RdBu_r', vmin=-m, vmax=m)
        ax.set_title(f'mode {k}: {title} (VQE)', fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8)
plt.show()''',
r'''MD:The fields are complex, but at this weak magnetisation and density they are
close to real: the imaginary part is about 1 % of the norm (colour scales differ
between rows). It grows with the plasma coupling — about ten times larger at
`N0 = 10¹⁸ m⁻³`. Small as it is here, dropping it changes the operator, as the
check in section 3 shows.

**On the paper's 8 × 8 grid** the same call with 12 layers and these seeds fails
validation for modes 0 and 1 (residuals of 1.5 % and 1.0 %). Success per random
start is low there, so the recorded runs use several starts per mode and report
the best accepted one; `paper/refine_xmode_paper.py` does exactly that and
keeps every attempt.

**Next:** `04_warm_starts.ipynb`, on choosing better initial angles than random
ones.''',
]

# ──────────────────────────────────────────────────────────────── 04 warm starts
NB04 = [
r'''MD:# 04 — Warm starts: better first guesses than random angles

A VQE run starts from random angles, and a random start can land in the basin
of the wrong mode (notebooks 01 and 02 show it happening). This notebook tries
four ways of choosing the starting angles, implemented in `src/`.

| method | module | what it needs as input |
|---|---|---|
| supervised network | `ml_warmstart_vqe.py` | grid, density, **exact target eigenvalue**; trained on recorded VQE solutions |
| physics-informed network (PINN) | `pinn_warmstart_vqe.py` | grid, density, **exact target eigenvalue**; trained on the energy itself, no labels |
| one PINN for all grids | `global_pinn_warmstart.py` | as above, plus a trained source grid |
| state prolongation | `transfer_warmstart.py` | a solved **coarser grid** — nothing exact |

**Read the third column first.** The three network predictors take the exact
eigenvalue of the target matrix as an input feature, so they are not
independent of the classical answer, and their results here are not evidence of
a speed-up. Only prolongation is oracle-free. **No recorded run uses any of
them;** a few X-mode scan points start from a previously solved vacuum VQE state
instead (`scripts/refine_density_vqe.py`).

Each method is scored on two numbers for the **starting** state, before any
optimisation: the energy relative to the target, `E/λ` (1 is perfect), and the
fidelity with the exact eigenvector, `F` (1 is perfect).

Runs in about five minutes.''',
SETUP % '''from scipy.optimize import minimize
from src import WarmStartPredictor, benchmark_warmstart, PINNWarmStartPredictor, GlobalPINNPredictor
from src.pinn_warmstart_vqe import ansatz_statevector, build_problem
from src.transfer_warmstart import ProlongationWarmStart
from scripts.plasma_sweep_statevector import DenseOrdinarySweepVQA

BETA = 4e5          # deflation weight used by the warm-start problems


def problem(nx, ny, n_layers, ne, mode_type='TM', k=0):
    """Energy function, exact eigenvalue and exact eigenvector for one configuration."""
    prob, lam = build_problem(nx, ny, n_layers, mode_type, k, ne, 'HEA', BETA, Lx=LX, Ly=LY)
    w, v = np.linalg.eigh(prob.M)
    return prob, lam, v[:, int(np.argmin(np.abs(w - lam)))]


def score(prob, lam, vec, theta):
    psi = ansatz_statevector(theta, prob.n, prob.n_layers, prob.ansatz_type)
    return {'E/λ': float(np.real(np.vdot(psi, prob.M @ psi))) / lam,
            'F': float(abs(np.vdot(vec, psi))**2)}


def random_score(prob, lam, vec, n=20, seed=0):
    rng = np.random.default_rng(seed)
    s = pd.DataFrame([score(prob, lam, vec, rng.uniform(-np.pi, np.pi, prob.n_params)) for _ in range(n)])
    return s.median().to_dict()''',
r'''MD:## 1. Supervised network

`WarmStartPredictor` trains one small network per configuration on angles from
earlier converged runs (`data/warmstart_data.json`); the trained networks are in
`warmstart_models/`. Here: the 4 × 4 grid with two layers, TM mode 0, in vacuum.''',
r'''np.random.seed(0)
ml = WarmStartPredictor(data_path=str(ROOT / 'data/warmstart_data.json'),
                        model_dir=str(ROOT / 'warmstart_models'))
prob, lam, vec = problem(2, 2, 2, 0.0)
theta = ml.predict(2, 2, 2, 'TM', 0, 0.0, target_eigenvalue=lam, noise_std=0.0)
pd.DataFrame({'random (median of 20)': random_score(prob, lam, vec),
              'supervised prediction': score(prob, lam, vec, theta)}).T''',
r'''MD:`benchmark_warmstart` then optimises from each kind of start (finite-difference
L-BFGS-B, as in the base class). Compare the final eigenvalue as well as the
iteration count: a random start can converge to an excited mode, and a
prediction this far from the target does not necessarily save iterations.''',
r'''np.random.seed(1)
bench = benchmark_warmstart(ml, 2, 2, 2, 'TM', 0, 0.0, n_trials=3)
print('exact mode-0 eigenvalue:', round(lam, 4))''',
r'''MD:## 2. Physics-informed network

`PINNWarmStartPredictor` needs no recorded solutions. Its loss is the circuit
energy itself (the Rayleigh quotient of the predicted angles), so it learns from
the operator directly. Train it on four densities and test it on a fifth it has
not seen:''',
r'''t0 = time.time()
pinn = PINNWarmStartPredictor(seed=0, Lx=LX, Ly=LY)
pinn.train([(2, 2, 4, 'TM', 0, ne) for ne in (0.0, 1e17, 1e18, 1e19)], verbose=False)
print(f'training: {time.time() - t0:.0f} s')

prob, lam, vec = problem(2, 2, 4, 5e17)
theta = pinn.predict(2, 2, 4, 'TM', 0, 5e17, target_eigenvalue=lam)
pd.DataFrame({'random (median of 20)': random_score(prob, lam, vec),
              'PINN prediction': score(prob, lam, vec, theta)}).T''',
r'''MD:## 3. Moving to a finer grid: angles do not transfer, states do

A network that outputs angles for one grid cannot serve a larger grid: the
number of angles changes, and the same angles mean a different state on more
qubits. `ProlongationWarmStart` works in **state space** instead: it takes the
field solved on the coarse grid, interpolates it onto the fine grid, and fits
the fine-grid circuit to that field. No exact information about the fine grid
is used.''',
r'''NE = 1e18
coarse = DenseOrdinarySweepVQA(2, 2, 4, mode_type='TM', Lx=LX, Ly=LY, plasma_density=NE)
_, params_coarse, _ = coarse.optimize_mode(0, seed=1, verbose=False)
fine = DenseOrdinarySweepVQA(3, 3, 6, mode_type='TM', Lx=LX, Ly=LY, plasma_density=NE)

t0 = time.time()
theta_fine, fit = ProlongationWarmStart(seed=0).predict(fine, 0, params_coarse, coarse)
print(f'4x4 -> 8x8: fitted to the prolonged field with fidelity {fit:.6f} in {time.time() - t0:.0f} s')

prob, lam, vec = problem(3, 3, 6, NE)
start = pd.DataFrame({'random (median of 20)': random_score(prob, lam, vec),
                      'prolonged from 4x4': score(prob, lam, vec, theta_fine)}).T
start''',
r'''MD:How much optimisation does that start save? Run L-BFGS-B to convergence
from the prolonged start and from five random starts, with exact gradients:''',
r'''def converge(theta0):
    # prob.energy is already divided by λ (it is E/λ plus the deflation term)
    hist = [prob.energy(theta0)]
    minimize(lambda t: prob.grad(t)[1], theta0, jac=lambda t: prob.grad(t)[0], method='L-BFGS-B',
             callback=lambda t: hist.append(prob.energy(t)), options={'maxiter': 500})
    return np.abs(np.array(hist) - 1)

rng = np.random.default_rng(3)
fig, ax = plt.subplots(figsize=(6, 3.4))
for i in range(5):
    ax.semilogy(converge(rng.uniform(-np.pi, np.pi, prob.n_params)), color='0.6', lw=1,
                label='random starts' if i == 0 else None)
ax.semilogy(converge(theta_fine), color='C3', lw=2, label='prolonged from 4x4')
ax.set(xlabel='L-BFGS-B iteration', ylabel='|E − λ| / λ', title='8 x 8 grid, TM mode 0, N_e = 10¹⁸ m⁻³')
ax.legend(fontsize=8)
plt.show()''',
r'''MD:## 4. One network for every grid

`GlobalPINNPredictor` shares one network across grid sizes, describing each
angle by its position in the circuit rather than by its index. The trained model
in `pinn_models/` saw grids up to 8 × 8 and five densities. Here it is asked for
an **unseen** grid (8 × 16) at an unseen density.

Predicting the angles directly does not work on unseen grids, for the reason
given in section 3. `predict_prolonged` predicts on the largest trained grid and
then prolongs the state, as above.''',
r'''import os
gp = GlobalPINNPredictor(seed=8, Lx=LX, Ly=LY,
                         model_path=os.path.relpath(ROOT / 'pinn_models/global_pinn_eval_qdepth_2.joblib'))
nx, ny, ne = 3, 4, 5e17
prob, lam, vec = problem(nx, ny, nx + ny, ne)
t0 = time.time()
direct = gp.predict(nx, ny, nx + ny, 'TM', 0, ne, target_eigenvalue=lam)
prolonged, _ = gp.predict_prolonged(nx, ny, nx + ny, 'TM', 0, ne, target_eigenvalue=lam,
                                    polish_source_steps=10)
print(f'{time.time() - t0:.0f} s')
pd.DataFrame({'random (median of 20)': random_score(prob, lam, vec),
              'direct prediction': score(prob, lam, vec, direct),
              'predicted + prolonged': score(prob, lam, vec, prolonged)}).T''',
r'''MD:## What to take from this

* The supervised network's start is only modestly better than random, and saves
  no iterations here. The PINN's start is close to exact on a density it never
  saw — but it was told the exact eigenvalue, so this does not show that it
  would help when the answer is unknown.
* Across grids, **state prolongation** is what works, and it is the one method
  here that uses no exact information about the target. On the 8 × 8 grid it
  converged in about 40 iterations, while four of five random starts stalled far
  from the mode.
* In the recorded runs, success depended on circuit depth and on trying several
  random starts, not on the starting angles.''',
]

NOTEBOOKS = {
    '01_vacuum_modes.ipynb': NB01,
    '02_ordinary_modes.ipynb': NB02,
    '03_extraordinary_modes.ipynb': NB03,
    '04_warm_starts.ipynb': NB04,
}


def main():
    force = '--force' in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith('--')]
    for name, spec in NOTEBOOKS.items():
        if only and not any(name.startswith(o) for o in only):
            continue
        path = ROOT / 'notebooks' / name
        if path.exists() and not force:
            print(f'kept      {path.relative_to(ROOT)}  (exists; --force overwrites it and its outputs)')
            continue
        nbf.write(build(spec), path)
        print(f'written   {path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
