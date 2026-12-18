# VQE Waveguide

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/Lyse9195/VQE_Waveguide/actions/workflows/ci.yml/badge.svg)](https://github.com/Lyse9195/VQE_Waveguide/actions/workflows/ci.yml)

A variational quantum eigensolver (VQE) for the electromagnetic cutoff modes
of rectangular waveguides, empty or filled with a cold magnetised plasma,
written in Python on top of Qiskit.

This repository holds the solver, the scripts that produced every reported run,
the recorded run archives, and the scripts that turn those archives into the
figures and tables of the accompanying paper (see [Citation](#citation)). The
physics and the results are explained in the paper. This README explains the
**code**: what is where, how the pieces fit together, and how to run them.

<p align="center">
  <img src="figures/repo_overview.png" alt="Repository overview" width="700">
</p>

---

## Contents

- [What the code does](#what-the-code-does)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start](#quick-start)
- [The solver package, `src/`](#the-solver-package-src)
- [Solver contracts](#solver-contracts)
- [The production solvers, `scripts/`](#the-production-solvers-scripts)
- [Run archives, `results/`](#run-archives-results)
- [Paper pipelines, `paper/`](#paper-pipelines-paper)
- [Notebooks](#notebooks)
- [Warm-start modules and their data](#warm-start-modules-and-their-data)
- [Tests and CI](#tests-and-ci)
- [Reproducibility notes](#reproducibility-notes)
- [Scope and limits](#scope-and-limits)
- [Citation](#citation) · [License](#license)

---

## What the code does

The transverse mode problem is discretised with finite differences on a
cell-centred grid of `2^nx × 2^ny` points. The grid is encoded in `nx + ny`
qubits, so a grid point is a computational basis state and the field is the
amplitude vector. A hardware-efficient circuit (one `Ry` per qubit per layer,
then a `CX` entangler) prepares the trial field, and L-BFGS-B minimises its
energy. Excited modes are found one after another by deflation.

One operator family covers three regimes, which differ only in the
coefficient the stencil carries:

| Regime | Operator on the grid | Eigenvalue | Qubits | Class |
|---|---|---|---|---|
| Vacuum (TM or TE) | `M = −∂xx − ∂yy` | `ω_cutoff² / c²` | `nx+ny` | `WaveguideModeVQA` |
| Ordinary (O) mode | `M + diag(ωp²/c²)`, a diagonal shift | `ω² / c²` | `nx+ny` | `WaveguideModeVQA` |
| Extraordinary (X) mode | the same stencil with a frequency-dependent Hermitian tensor `A(ω)` | `ω² / c²`, self-consistent in `ω` | `nx+ny+1` | `XModeTensorVQA` |

Wall conditions are built into the corner entries of the 1-D stencils:
Dirichlet for TM (corner `3`) and Neumann for TE (corner `1`), against an
interior diagonal of `2`. No ghost points and no penalty terms are needed. The
X-mode operator is complex Hermitian and is made real by one ancilla qubit
("realification"). Its frequency is found by bisection on
`g(ω) = c·√λ_k(ω) − ω = 0`, with one VQE solve per bisection step.

Every VQE result is checked against **the same discrete matrix**, which the
solver also builds densely (`M_dense`, or `build_H(ω)` for X mode). The
reference is the exact eigenpair of that matrix, not a continuum formula.

---

## Repository layout

```
├── src/                     the solver package (import as `src`)
│   ├── coldplasma_vqe_waveguide.py   WaveguideModeVQA: vacuum + O mode, the core
│   ├── xmode_tensor_vqe_waveguide.py XModeTensorVQA: tensor X mode + bisection
│   ├── reduced_basis_waveguide.py    sparse O-mode operator (fine-grid reference)
│   ├── budgeted_optimization.py      L-BFGS-B multistart with a hard call cap
│   ├── pinn_warmstart_vqe.py         PINN warm start + fast exact simulator
│   ├── ml_warmstart_vqe.py           supervised MLP warm start
│   ├── physical_warmstart.py         physical-input warm start
│   ├── transfer_warmstart.py         cross-grid warm start
│   └── global_pinn_warmstart.py      one PINN across grid sizes
├── scripts/                 the subclasses and drivers that produced the runs
├── results/                 recorded run archives (content-addressed)
├── paper/                   figure/table pipelines, figure data, submitted figures
├── notebooks/               tutorial notebooks 01–04 + the paper sweeps (05)
├── tests/                   pytest suite (59 tests)
├── data/, warmstart_models*/, pinn_models/   warm-start training data and models
├── figures/                 README images
├── requirements.txt         loose runtime requirements
├── requirements-paper.txt   exact versions used for the recorded runs
└── pyproject.toml           package metadata (`pip install -e .`)
```

---

## Installation

The package directory is `src/`, imported as `src`
(`from src import WaveguideModeVQA`). An editable install makes that import
work from anywhere:

```bash
pip install -e .              # solver only
pip install -e ".[dev]"       # + pytest
pip install -e ".[notebooks]" # + Jupyter, to run the notebooks
```

To use the **exact** environment that produced the recorded runs (Python
3.12.3), install the pinned versions instead:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-paper.txt
.venv/bin/pip install -e . --no-deps
```

The grid study in `paper/vqe_grids/` also compiles a small C++ gradient kernel,
which needs `g++` (see [its section](#paper-pipelines-paper)).

---

## Quick start

Each example runs in under a minute on the smallest grid the solver accepts
(`nx = ny = 2`, i.e. 4×4 cells).

**Vacuum mode.**

```python
from src import WaveguideModeVQA

solver = WaveguideModeVQA(nx=2, ny=2, n_layers=4, mode_type='TM',
                          Lx=0.015, Ly=0.010)          # 15 × 10 mm guide
lam, params, history = solver.optimize_mode(0, seed=1, verbose=False)
print(solver.compute_cutoff_frequency(lam) / 1e9, 'GHz')
print(solver.last_optimization_diagnostics[-1]['relative_residual'])
```

`optimize_mode(k)` returns the **raw** eigenvalue estimate `λ`, the circuit
angles and the optimisation history. It raises `RuntimeError` if no attempt
passes validation (see [Solver contracts](#solver-contracts)). Modes are solved
in order: call `optimize_mode(0)`, then `optimize_mode(1)`, and so on.

**Ordinary mode, Gaussian plasma.**

```python
import numpy as np
from src import WaveguideModeVQA

Lx, Ly, N0 = 0.015, 0.010, 1e18                        # N0 in m^-3
gauss = lambda x, y: N0 * np.exp(-((x - Lx/2)**2 / (2*(Lx/4)**2)
                                   + (y - Ly/2)**2 / (2*(Ly/4)**2)))
solver = WaveguideModeVQA(nx=2, ny=2, n_layers=4, mode_type='TM',
                          Lx=Lx, Ly=Ly, Ne_func=gauss)
lam, params, _ = solver.optimize_mode(0, seed=1, verbose=False)
exact = np.linalg.eigvalsh(solver.M_dense)[0]          # the dense reference
print(abs(lam - exact) / exact)
```

**Extraordinary mode.** A classical self-consistent solve, then the variational
one:

```python
import numpy as np
from src import XModeTensorVQA

x = XModeTensorVQA(nx=2, ny=2, B0=0.1, plasma_density=1e17, n_layers=3)
omega_ref, psi_ref, _ = x.solve_xmode(k=0, verbose=False)          # dense eigh
omega, psi, history, params = x.solve_xmode_vqe(k=0, seed=0, verbose=False)
print(omega_ref / (2*np.pi*1e9), omega / (2*np.pi*1e9), 'GHz')
print(x.last_xmode_diagnostics['relative_residual'])
```

**Sparse fine-grid reference** (no circuits, no dense matrix):

```python
from scipy.sparse.linalg import eigsh
from src import omode_operator

M = omode_operator(8, 7, plasma_density=1e18)      # 256 × 128 cells
print(eigsh(M, k=3, sigma=0, which='LM')[0])
```

---

## The solver package, `src/`

### `coldplasma_vqe_waveguide.py`: `WaveguideModeVQA`

The core class. Everything else subclasses it or reuses its pieces.

- **Construction** builds the physics once:
  - `M_dense`, the dense discrete operator;
  - `plasma_potential_flat`, `ωp²/c²` on the grid;
  - `H_ops`, the operator written as Pauli terms, with cyclic-shift unitaries
    `V` and `W` for the off-diagonal stencil entries.

  Key arguments:
  - `nx`, `ny`: qubits per axis (`≥ 2`);
  - `n_layers`: base depth;
  - `extra_layers_per_mode`: depth added per mode index `k`;
  - `mode_type`: `'TM'` or `'TE'`;
  - `ansatz_type`: `'HEA'` (linear CX chain, the default), `'CIRC'` (ring) or
    `'ALT'` (brick);
  - `Lx`, `Ly`: guide size in metres;
  - `Ne_func(x, y)` or a uniform `plasma_density`: the electron density in
    m⁻³.
- **`ansatz(params, k)`** returns the Qiskit circuit for mode `k`.
- **`cost_function(params, k, beta)`** evaluates the energy with Qiskit's
  `StatevectorEstimator`. A nonzero `beta` adds the deflation penalty against
  the stored lower modes, and the TE gauge penalty in vacuum. `beta = 0`
  returns the raw energy.
- **`optimize_mode(k, ...)`**: up to `max_attempts` random starts, each
  optimised with L-BFGS-B (`maxiter`), then validated (see
  [Solver contracts](#solver-contracts)). `seed=` makes the starts
  reproducible.
- **`last_optimization_diagnostics`** records energy, relative residual,
  overlap bounds and acceptance for every attempt.
- **`reconstruct_field`**, **`compute_cutoff_frequency`**,
  **`print_plot_parameters`**, **`print_plasma_info`** and **`plot_converge`**
  are output helpers.
- **Options:**
  - `set_shift_implementation('incrementer' | 'dense')` selects how the shift
    unitaries are built as gates (`append_incrementer` is the explicit
    modular +1);
  - `set_uniform_plasma_shortcut` treats a uniform plasma as a constant
    offset.

The constructor also accepts `simulation='shots'`. Finite-shot simulation is
**not part of this repository**: without an external backend module, that
setting raises `RuntimeError`. Every result here is a statevector simulation.

### `xmode_tensor_vqe_waveguide.py`: `XModeTensorVQA`

The extraordinary mode at `k_z = 0` with an axial magnetic field `B0`.

- **The operator.** `stix_SD(ω)` and `tensor_A(ω)` give the cold-plasma
  dielectric response on the grid. `build_H(ω)` assembles the complex
  Hermitian operator. The wall condition is the tensor flux `n · A∇H_z = 0`,
  which becomes plain Neumann only where the coupling vanishes. `realify(H)`
  doubles it into a real symmetric matrix on one extra qubit.
- **Classical solve.** `solve_xmode(k)` finds `ω` by bisection on a bracketed
  branch above the R cutoff (`r_cutoff()`), using dense eigenvalues at each
  step. This is the reference.
- **Variational solve.** `solve_xmode_vqe(k)` runs the same bisection, with
  `λ_k(ω)` supplied by a VQE at frozen `ω`. Each step is warm-started from the
  previous one, with `n_restarts` starts and `maxiter_inner` iterations. The
  outer loop stops when the bracket's relative width drops below `tol`. It
  returns `(ω, ψ, ω history, angles)`.
- **Checks.** `solution_diagnostics(ω, ψ)` and `last_xmode_diagnostics`
  report the residual of the nonlinear eigenpair and the gauge overlap.
- **Statevector only.** It refuses any other simulation setting.

### `reduced_basis_waveguide.py`

- `omode_operator(nx, ny, ...)` builds the **same** O-mode operator as the
  solver, but as a `scipy.sparse` matrix with no circuits. That makes
  256 × 128 grids feasible; the grid study's fine-grid reference uses it.
- `solve_reduced_omode` projects the operator onto the lowest vacuum sine
  modes (Rayleigh–Ritz). It reports residuals in the full discrete space, which
  are projection errors, not continuum errors.

### `budgeted_optimization.py`

`budgeted_lbfgsb(cost, starts, max_evaluations)` runs L-BFGS-B over several
starts under one shared, hard cap on objective calls, including partial
finite-difference gradients. It is used by `XModeTensorVQA` when
`max_evaluations_inner` is set, for fair comparisons between methods.

### Warm-start modules

`pinn_warmstart_vqe.py`, `ml_warmstart_vqe.py`, `physical_warmstart.py`,
`transfer_warmstart.py` and `global_pinn_warmstart.py` are covered
[below](#warm-start-modules-and-their-data). One function in them is used by
the production solvers: `pinn_warmstart_vqe.ansatz_statevector`, a fast exact
NumPy simulator of the same circuit.

---

## Solver contracts

These rules hold across the package. The tests check most of them.

- **Validation against the discrete operator.** An attempt is accepted only
  if:
  - its energy is finite and positive;
  - the relative eigenpair residual `‖Mψ − λψ‖ / |λ|` is below `residual_tol`
    (default 5 %; the paper runs used 1 %);
  - every squared overlap with a stored lower mode is below `overlap_tol`.

  Otherwise the next random start is tried.
- **Failures raise and are not stored.** A failed mode raises `RuntimeError`.
  Only accepted states enter `optimized_states`, `optimized_circuits` and
  `eigenvalues`. Read the diagnostics attributes to see why an attempt failed.
- **Raw energies.** The returned eigenvalue is re-evaluated with zero
  penalty. The history records the penalised objective that was minimised.
- **Order and deflation.** `k` must equal the number of modes already solved.
  The deflation weight is twice the largest absolute row sum of the operator, a
  bound on the spectrum that needs no diagonalisation.
- **Grids.** `nx, ny ≥ 2`, and grid sizes are powers of two.
- **X-mode excited states use exact lower eigenvectors for deflation.** These
  are rebuilt from `build_H(ω)` at every bisection frequency. This is
  classical assistance, and any result built on it should say so.
- **Frequency accuracy is not field accuracy.** Since `f ∝ √λ`, a small
  frequency error can sit beside a large field residual. Report both.

---

## The production solvers, `scripts/`

The archived runs were not produced by the base classes alone, but by two
subclasses in `scripts/plasma_sweep_statevector.py`:

- **`DenseOrdinarySweepVQA`** (O mode) and **`AdjointXSweepVQA`** (X mode) keep
  the base classes' operator, ansatz, deflation, acceptance test and (for X)
  bisection. They replace only the gradient: exact adjoint statevector
  derivatives instead of finite differences. That makes runs at 84–119
  parameters practical, and about 9× faster for X mode.
- **They follow a different optimiser path from the base classes.** A recorded
  seed reproduces its number only with the same subclass and the same budget.

The other scripts drive or post-process the runs:

| Script | Role |
|---|---|
| `refine_density_vqe.py` | targeted deeper re-runs for notebook 05: fresh starts that freeze only already-validated lower modes. `NearCutoffXSweepVQA` adds a guarded lower bracket and a vacuum-VQE warm start for X points near the R cutoff. `--base <run dir> [--only ...]` |
| `export_paper_density_runs.py` | transcribes the accepted runs of the density archive to text at full precision, without re-running anything |
| `_gen_plasma_sweeps_notebook.py`, `_extend_plasma_density_notebook.py` | generate `notebooks/05_plasma_parameter_sweeps.ipynb` |
| `_run_density_notebook.py` | executes notebook 05, saving outputs even if a long cell fails |
| `_gen_tutorial_notebooks.py`, `_run_notebook.py` | write and execute the tutorial notebooks 01–04 |

---

## Run archives, `results/`

Each run directory is named by a hash of its configuration
(`results/<study>/<config-hash>/`). Its `metadata.json` records:
- the configuration;
- the Python and library versions;
- `source_hashes`, the SHA-256 of the solver files that produced it.

Long runs are checkpointed per attempt (`*_attempt_NNN.json`, plus `.npz` with
angles and states), so rejected attempts remain on record. A `run.log` gives a
one-line-per-attempt summary.

| Archive | What it holds |
|---|---|
| `22_plasma_parameter_sweeps/7162025d6a0a/` | notebook 05's density and field sweeps for vacuum, O and X, with the classical references. `shared_density/131ecb26fe68/` holds the refined runs and `vqe_diagnostics_with_refinement.csv`, one row per accepted, skipped or failed run. |
| `xmode_paper_refinement/f61d1e85d041/` | the X-mode multistart: 16 random starts each for modes 0 and 1 (8 at 12 and 8 at 16 base layers) and one for mode 2. Every attempt is recorded, accepted or not. |
| `xmode_scan_tight_bisection/7965045abfea/` | the X density-scan points, re-solved at a tight bisection |
| `vqe_grids/26fc42bb3e00/` | the grid study: ten repeated solve sequences per case, across grid sizes and densities. Files are named by job: `O_<nx>_<ny>_<N0/10¹⁸>_<repeat>`, `X_<k>_3_<N0/10¹⁸>_<repeat>`, and `long_5_4_9_<repeat>` for the 6000-iteration O re-runs. |

The X rows of the mode table are not archived here. `paper/tighten_xmode_bisection.py`
recomputes them from `xmode_paper_refinement/` (see below).

---

## Paper pipelines, `paper/`

Two kinds of script live here. *Producers* run VQE and write archives.
*Renderers* read archives and draw figures or tables without optimising.
Run everything from the repository root.

### Figures and tables

| Output | Renderer | Reads |
|---|---|---|
| Vacuum mode fields | `make_vacuum_mode_fields.py` → `paper/figs/` | nothing (analytic modes) |
| O- and X-mode field plots | `numerical_results_figures.ipynb`, re-exported by `regen_omode_figures.py` and `regen_xmode_figures.py` → `paper/results_figures/` | `paper/figdata/omode_vqe.json`, `xmode_vqe.json` |
| O and X density scans | `make_density_scans.py [outdir]` → `paper/figs/` | the density archive, `xmode_scan_tight_bisection/`, `vqe_grids/` |
| Grid-study figure | `vqe_grids/grid_errors.py` → `paper/vqe_grids/` | `vqe_grids/summary.csv`, `fine_comparison.csv` |
| Mode table, vacuum and O rows | `scripts/export_paper_density_runs.py` (writes the `*_exact_runs.txt` transcripts) | the density archive's per-run JSON |
| Mode table, X rows | `tighten_xmode_bisection.py` (also the producer) | `xmode_paper_refinement/`, writes `xmode_tight_bisection/` |
| Grid-scaling table | `vqe_grids/report.py`, `vqe_grids/references.py` | `vqe_grids/26fc42bb3e00/`, `final_additions/grid.csv` |

`paper/submitted_figs/` holds the exact figure files of the arXiv submission,
to compare against a regenerated figure. A regenerated figure may differ in
resolution or layout detail, because some were exported with other settings
or library versions. The data are the same.

### Figure data and provenance

- `rebuild_omode_figdata.py` and `rebuild_xmode_figdata.py` copy the accepted
  runs from the archives into `paper/figdata/*.json`. They abort unless every
  copied number reproduces the archive to `1e-9`, and they never optimise.
- `refresh_provenance.py` updates the input hashes in
  `paper/results_figures/provenance.json` and `notebook_provenance.json`
  after figure data change.
- `current_residual_audit.json` records the field residuals that the figures
  show.

### Producers

| Script | Produces |
|---|---|
| `refine_xmode_paper.py` | `xmode_paper_refinement/`: escalating-depth multistart at the paper configuration, every attempt checkpointed |
| `tighten_xmode_bisection.py` | `results/xmode_tight_bisection/` (not included; created when you run it): re-solves each accepted X state from its recorded seed and depth with the outer bisection tightened to `tol = 1e-7` |
| `tighten_xmode_scan.py` | `xmode_scan_tight_bisection/`: the same for the density-scan points |
| `vqe_grids/run.py` | `vqe_grids/26fc42bb3e00/`: the grid study |
| `final_additions/study.py` | `final_additions/grid.csv`: the fine-grid campaign |

**Shared and support files:**
- `make_figures.py` is an older figure generator, kept because the producers
  import its shared constants: grid, `B0`, `N0` and the Gaussian profile.
- `verify_paper12.py` recomputes a manuscript's numeric claims directly from
  the equations; `tighten_xmode_bisection.py` imports constants from it.
- `run_native_solver_benchmark.py` and `run_tm11_grid_depth.py` are vacuum
  benchmarks with the unmodified base solver. The field-figure notebook and
  `final_additions/study.py` import them.

### The grid study, `paper/vqe_grids/`

This study uses a compiled adjoint-gradient kernel. Its run order:

```bash
g++ -O3 -shared -fPIC paper/vqe_grids/adjoint.cpp -o paper/vqe_grids/adjoint.so
OPENBLAS_NUM_THREADS=1 python paper/vqe_grids/run.py     # producer, long
OPENBLAS_NUM_THREADS=1 python paper/vqe_grids/check.py   # kernel vs NumPy adjoint
python paper/vqe_grids/references.py                     # same-grid + fine-grid references
python paper/vqe_grids/x_refinement.py                   # classical X cutoffs
python paper/make_density_scans.py                       # density scans (calls report.py)
python paper/vqe_grids/grid_errors.py                    # grid-study figure
```

`run.py` is pinned to the recorded archive and skips work that is already
checkpointed, so the renderers run in seconds from the committed results. The
CSV files in `paper/vqe_grids/` and `paper/final_additions/` are the study's
tabulated outputs. `paper/vqe_grids/README.md` documents their columns.

---

## Notebooks

Notebooks 01–04 are a tutorial: small versions of what the repository does at
scale, on an 8 × 4 grid (5 qubits, 6 for the X mode). They run in minutes, and
every number they print is checked against the exact eigenpairs of the same
discrete operator. Notebook 05 produced the recorded density runs.

| Notebook | What it shows | Runtime |
|---|---|---|
| `01_vacuum_modes.ipynb` | The operator and its wall conditions; the classical reference and its distance from the continuum (second-order grid convergence); one solve with the base class, then TM and TE modes with the production subclass; checking which exact mode each VQE state is. | < 1 min |
| `02_ordinary_modes.ipynb` | Uniform plasma as an exact shift; a Gaussian plasma at `9 × 10¹⁸ m⁻³`; a solve that converges to the *wrong* mode with a tiny residual; a solve the solver refuses; a density sweep; VQE error versus discretisation error. | < 1 min |
| `03_extraordinary_modes.ipynb` | Stix parameters and the R cutoff; checks on the complex Hermitian operator and its realification; the nonlinear eigenproblem; the variational bisection; complex fields. | ≈ 4 min |
| `04_warm_starts.ipynb` | The four warm-start methods of `src/`, scored on their starting states. States which of them use the exact eigenvalue as an input. | ≈ 5 min |
| `05_plasma_parameter_sweeps.ipynb` | **The producer of the density archive.** Density and magnetic-field sweeps for vacuum, O and X with the production solvers, executed. | hours |

The tutorial notebooks are written by `scripts/_gen_tutorial_notebooks.py` and
executed with `python scripts/_run_notebook.py notebooks/<name>.ipynb`. The
generator does not overwrite an existing notebook unless given `--force`.

Notebook 05 was numbered 22 when its runs were recorded, so its results
directory is still `results/22_plasma_parameter_sweeps/`. It is generated by
`scripts/_gen_plasma_sweeps_notebook.py` (with
`scripts/_extend_plasma_density_notebook.py`) and executed with
`python scripts/_run_density_notebook.py`. Two things to know before re-running it:

- Its paper-figure cells were edited by hand after generation, so the generator
  refuses to overwrite it unless given `--force`.
- Its run directory is named by a hash that includes the SHA-256 of the solver
  files. `src/coldplasma_vqe_waveguide.py` changed after the recorded run (the
  optional finite-shot code was moved out of it), so a re-run computes a new
  run ID and starts from scratch instead of reusing `7162025d6a0a/`.

---

## Warm-start modules and their data

Before the production runs, several ways of choosing better initial angles than
random ones were explored. The modules remain, because the production code
imports one of them and the tests cover them:

| Module | Idea | Data |
|---|---|---|
| `ml_warmstart_vqe.py` | supervised MLP per configuration, predicting angles from the problem parameters. **Its legacy predictor takes an exact classical eigenvalue as an input feature, so it is not an independent speedup.** | `data/warmstart_*.json`, `warmstart_models*/` |
| `pinn_warmstart_vqe.py` | label-free physics-informed network trained on the Rayleigh quotient (NumPy only). Also exports `ansatz_statevector`, the fast simulator used by the production solvers. | — |
| `physical_warmstart.py` | supervised predictor that uses physical inputs only and never the target spectrum, with explicit model provenance | — |
| `transfer_warmstart.py` | cross-grid transfer. Transferring **parameters** fails; prolonging the **state** from a coarser grid works. | — |
| `global_pinn_warmstart.py` | one PINN for all grid sizes. Unseen grids need `predict_prolonged`. | `pinn_models/` |

Notebook 04 tries all of them. Note that the PINN predictors also take the exact
target eigenvalue as an input feature; only state prolongation is oracle-free.
None of the reported runs uses an ML warm start. Some X density-scan points
start from a previously accepted **vacuum VQE** state instead (see
`scripts/refine_density_vqe.py`).

---

## Tests and CI

```bash
pip install -e ".[dev]"
pytest                                                   # all 59 tests
pytest --deselect tests/test_xmode_tensor.py::test_selfconsistent_vqe_matches_classical   # fast run
```

| File | Covers |
|---|---|
| `test_vqe_eigenvalues.py` | operator shape and symmetry; plasma raises the spectrum; VQE ground mode vs exact diagonalisation |
| `test_solver_validation.py` | acceptance, rejection, raw-energy return, mode ordering, the TE gauge mode |
| `test_xmode_tensor.py` | vacuum limit of the tensor operator, Hermiticity, realification, classical and variational self-consistent solves |
| `test_budgeted_optimization.py` | hard evaluation caps, shared budgets, cap forwarding through the X bisection |
| `test_reduced_basis.py` | sparse operator vs dense operator; reduced-basis residuals |
| `test_plasma_sweep_statevector.py` | the adjoint simulator against circuit energies and gradients |
| `test_targeted_density_refinement.py` | the targeted re-run logic of `refine_density_vqe.py` |
| `test_pinn_warmstart.py`, `test_global_pinn.py` | the PINN warm starts |

One test, `test_selfconsistent_vqe_matches_classical`, runs a real nested
bisection-plus-VQE solve and takes about 5 minutes. The full suite takes
roughly 10–15 minutes on a laptop, because the linear algebra is
multithreaded. `conftest.py` puts the repository root on `sys.path`, so bare
`pytest` can import `scripts`. GitHub Actions
(`.github/workflows/ci.yml`) runs the suite on Python 3.10–3.12.

---

## Reproducibility notes

- **Runs are deterministic given the seed, the solver class, the budget and
  the library versions.** For example, re-running X-mode seed 70120 with
  `AdjointXSweepVQA` and its recorded budget gives 10.137160088567 GHz,
  identical to every printed digit. The budget (`maxiter`, `max_attempts`,
  depth) is in each archive's `metadata.json`.
- **Library versions matter.** A different SciPy or BLAS can take a different
  optimiser path from the same seed. `requirements-paper.txt` pins the
  versions used.
- **Accelerated evaluators reproduce energies, not optimiser paths.** The
  adjoint subclasses and the base classes reach the same energies for the same
  angles, but they do not follow the same trajectory, so don't mix them in one
  comparison.
- **Renderers never optimise.** Re-drawing a figure from the archives takes
  seconds. Re-running a producer takes minutes to hours.

---

## Scope and limits

- All results are **ideal statevector simulations**. The adjoint gradients
  and dense evaluators speed up the *simulation* only. They are not a
  statement about quantum measurement cost or quantum advantage.
- Validation certifies an eigenpair of the **discrete** operator to the stated
  residual. It does not certify that the lowest remaining mode was found, nor
  continuum accuracy. Discretisation error is a separate quantity, measured by
  the grid study.
- The X-mode solver treats `k_z = 0` with an axial field, and deflates excited
  X modes with exact lower eigenvectors.
- Finite-shot simulation, hardware noise and resource estimates are outside
  this repository.

---

## Citation

If you use this code, please cite the paper:

```bibtex
@article{sanchezmelian_vqe_waveguide,
  title   = {A variational quantum eigensolver for electromagnetic modes
             in cold-plasma-filled waveguides},
  author  = {S{\'a}nchez Meli{\'a}n, J. M. and Amor Roca, G. and
             Mantsinen, M. J. and Cabrera, E.},
  journal = {arXiv preprint arXiv:2612.26737},
  year    = {2026}
}
```

and the repository: <https://github.com/Lyse9195/VQE_Waveguide>.

## License

MIT. See [LICENSE](LICENSE).
