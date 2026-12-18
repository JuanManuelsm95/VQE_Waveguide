"""Build Figures 3 and 5 with repeated VQE error bars from the repository root.
Run .venv/bin/python paper/make_density_scans.py [outdir].
The original single-run renderer remains available as figure().
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ('results/22_plasma_parameter_sweeps/7162025d6a0a/'
               'shared_density/131ecb26fe68')
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'paper/figs'
OUT.mkdir(parents=True, exist_ok=True)

# physical constants, matching src/coldplasma_vqe_waveguide.py
QE, ME, EPS0 = 1.602176634e-19, 9.1093837015e-31, 8.8541878128e-12
B0 = 0.1
OMEGA_C = QE * B0 / ME
N_SCALE = 1e18
LX, LY = 0.015, 0.010
X_GRID = (3, 3)          # the X-mode calculation uses an 8x8 grid

COLORS = ['C0', 'C1', 'C2']


def discrete_peak_fraction():
    """max of the sampled Gaussian, as a fraction of its continuum peak.

    The bound in Eq. (14) uses max_Omega wp^2 over the *sampled* coefficients.
    On a cell-centred grid the sample points straddle the centre of the guide,
    so the largest sampled density is strictly below N_0 and the bound sits
    correspondingly lower. Using the continuum peak overestimates it by up to
    0.6 GHz at the densities scanned here.
    """
    nx, ny = 2**X_GRID[0], 2**X_GRID[1]
    x = (np.arange(nx) + 0.5) * LX / nx
    y = (np.arange(ny) + 0.5) * LY / ny
    gx = np.exp(-0.5 * ((x - LX/2) / (LX/4))**2)
    gy = np.exp(-0.5 * ((y - LY/2) / (LY/4))**2)
    return float(np.outer(gy, gx).max())


PEAK_FRACTION = discrete_peak_fraction()


def r_cutoff_ghz(n0):
    """f_R^max for a Gaussian profile whose continuum peak density is n0."""
    wp2 = QE**2 * np.asarray(n0) * PEAK_FRACTION / (ME * EPS0)
    return (OMEGA_C/2 + np.sqrt(OMEGA_C**2/4 + wp2)) / (2*np.pi*1e9)


def classical(kind):
    rows = list(csv.DictReader((BASE / f'{kind}_Nmax_9e+18_classical.csv').open()))
    branches = defaultdict(list)
    recorded_r = {}
    for r in rows:
        if r['status'] != 'available':
            continue
        k = int(float(r['rank']))
        n0 = float(r['parameter'])
        branches[k].append((n0, float(r['f_GHz'])))
        if r.get('R_GHz'):
            recorded_r[n0] = float(r['R_GHz'])
    return {k: np.array(sorted(v)).T for k, v in branches.items()}, recorded_r


def markers(kind):
    rows = list(csv.DictReader((BASE / 'vqe_diagnostics_with_refinement.csv').open()))
    out = defaultdict(list)
    for r in rows:
        if r['kind'] != kind or r['status'] != 'accepted':
            continue
        if float(r['limit']) != 9e18:
            continue
        out[int(float(r['rank']))].append(
            (float(r['parameter']), float(r['f_GHz']),
             float(r['frequency_error_pct']), float(r['field_residual_pct'])))
    return {k: sorted(v) for k, v in out.items()}


def figure(kind, filename, with_cutoff):
    branches, recorded_r = classical(kind)
    marks = markers(kind)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout='constrained')
    for k in sorted(branches):
        n0, f = branches[k]
        ax.plot(n0/N_SCALE, f, '-', color=COLORS[k], lw=1.8,
                label=f'Mode {k}: classical')
    for k in sorted(marks):
        pts = np.array([(p[0], p[1]) for p in marks[k]]).T
        ax.plot(pts[0]/N_SCALE, pts[1], 'o', mfc='none', ms=9, mew=1.8,
                color=COLORS[k], linestyle='none', label=f'Mode {k}: VQE')

    if with_cutoff:
        grid = np.linspace(0, 9e18, 400)
        ax.plot(grid/N_SCALE, r_cutoff_ghz(grid), 'k--', lw=1.6,
                label='R cutoff')
        # cross-check against the value recorded in the sweep
        worst = max(abs(r_cutoff_ghz(n0) - rec) for n0, rec in recorded_r.items())
        print(f'  R-cutoff check: max |analytic - recorded| = {worst:.3e} GHz')
        if worst > 1e-6:
            raise SystemExit('R-cutoff curve disagrees with the recorded sweep')

    ax.set_xlabel(r'Peak electron density $N_0$ ($10^{18}$ m$^{-3}$)')
    ax.set_ylabel('Cutoff frequency (GHz)')
    ax.grid(alpha=0.25)
    ax.set_xlim(left=-0.15)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.16),
              ncol=3, frameon=False, fontsize=9)

    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{filename}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f'  plotted markers ({kind}):')
    for k in sorted(marks):
        for n0, f, err, res in marks[k]:
            print(f'    mode {k}  N0={n0:9.3g}  f={f:10.6f} GHz  '
                  f'err={err:.4g}%  resid={res:.4g}%')


if __name__ == '__main__':
    from vqe_grids.report import generate
    generate(OUT)
