"""Rebuild the O-mode entries of paper/figdata from the notebook-22 refinement runs.

The archived ordinary-mode entries in ``figdata/omode_vqe.json`` predate the
notebook-22 targeted refinement and failed their own field-residual tolerance.
This script transcribes the accepted refinement runs in their place. It performs
no new optimisation and no interpolation: fields come from the saved NPZ
checkpoints, and every transcribed number is cross-checked against
``vqe_diagnostics_with_refinement.csv`` before anything is written.

The uniform-density ``sweep`` block is left untouched; it was already consistent.

Usage (from the repository root, WSL project environment):
    ./.venv/bin/python paper/rebuild_omode_figdata.py
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PAPER))

from src.coldplasma_vqe_waveguide import WaveguideModeVQA      # noqa: E402

LX, LY = 0.015, 0.010          # waveguide cross-section [m]
SIG_X, SIG_Y = LX / 4, LY / 4  # Gaussian widths
# Paper O-mode operator: 16 x 8 grid, TM; Gaussian peak N0_GAUSS.
OMODE = dict(nx=4, ny=3, n_layers=4, mode_type="TM", Lx=LX, Ly=LY)
N0_GAUSS = 9.0e18


def gaussian_ne(N0, sx=SIG_X, sy=SIG_Y, Lx=LX, Ly=LY):
    """Gaussian density profile, centred, sigma = L/4 (paper Eq. 2)."""
    return lambda x, y: N0 * np.exp(-((x - Lx / 2) ** 2) / (2 * sx ** 2)
                                    - ((y - Ly / 2) ** 2) / (2 * sy ** 2))


BASE = (ROOT / 'results/22_plasma_parameter_sweeps/7162025d6a0a'
                '/shared_density/131ecb26fe68')
DIAGNOSTICS = BASE / 'vqe_diagnostics_with_refinement.csv'
FIGDATA = PAPER / 'figdata/omode_vqe.json'
AUDIT = PAPER / 'results_figures/current_residual_audit.json'

C = 299792458.0
LIMIT = 9e18
# Point 0 is the vacuum end of the shared-density sweep; point 20 is the peak.
POINTS = {'vacuum': 0, 'plasma': 20}
RTOL = 1e-9     # cross-check tolerance against the recorded diagnostics


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_path(row):
    """Mirror the path resolution used by scripts/export_paper_density_runs.py."""
    kind, rank, point = row['kind'], int(float(row['rank'])), int(row['point'])
    stage = row['stage']
    if stage == 'targeted retry':
        folder = BASE / 'targeted_refinement/O_mode2'
    elif stage == 'near R cutoff':
        folder = BASE / f'targeted_refinement/{kind}_mode{rank}_near_cutoff'
    else:
        folder = None
    if folder is not None:
        return folder / f"attempt_{int(float(row['attempt'])):03d}.json"
    parent = BASE / 'retries_0ed7425b05ae' if float(row['layers_base']) == 12 else BASE
    return parent / f'{kind}_Nmax_9e+18/{kind}_p{point}_rank{rank}.json'


def select(rows, tag):
    chosen = []
    for rank in range(3):
        matches = [r for r in rows
                   if r['kind'] == 'O'
                   and float(r['limit']) == LIMIT
                   and int(r['point']) == POINTS[tag]
                   and int(float(r['rank'])) == rank
                   and r['status'] == 'accepted']
        if len(matches) != 1:
            raise SystemExit(f'{tag} rank {rank}: expected 1 accepted row, got {len(matches)}')
        chosen.append(matches[0])
    return chosen


def transcribe(tag, rows, solver, exact):
    entries, audit, report = [], {}, []
    for rank, row in enumerate(rows):
        json_path = record_path(row)
        npz_path = json_path.with_suffix('.npz')
        saved = json.loads(json_path.read_text())
        if saved['status'] != 'accepted':
            raise SystemExit(f'{json_path} is not an accepted run')

        arrays = np.load(npz_path, allow_pickle=False)
        psi = np.asarray(arrays['psi'])
        if np.abs(psi.imag).max() > 1e-10 * np.abs(psi).max():
            raise SystemExit(f'{npz_path}: unexpected imaginary part in an O-mode state')
        psi = np.real(psi)
        psi = psi / np.linalg.norm(psi)
        # Global sign is arbitrary; fix it deterministically for reproducible plots.
        if psi[np.argmax(np.abs(psi))] < 0:
            psi = -psi

        matrix_psi = solver.M_dense @ psi
        lam = float(psi @ matrix_psi)
        residual = float(np.linalg.norm(matrix_psi - lam*psi) / (abs(lam) * np.linalg.norm(psi)))
        frequency = C * np.sqrt(lam) / (2*np.pi)

        # ---- cross-checks against the recorded diagnostics -------------------
        for name, got, want in (
            ('raw_energy', lam, float(saved['raw_energy'])),
            ('f_GHz', frequency/1e9, float(row['f_GHz'])),
            ('field_residual_pct', 100*residual, float(row['field_residual_pct'])),
        ):
            if not np.isclose(got, want, rtol=RTOL, atol=0):
                raise SystemExit(f'{tag} rank {rank}: {name} mismatch — '
                                 f'recomputed {got!r} vs recorded {want!r}')

        field = psi.reshape(2**solver.ny, 2**solver.nx)
        entries.append({
            'k': rank,
            'lam_vqe': lam,
            'lam_exact': float(exact[rank]),
            'field': field.tolist(),
            'history': np.asarray(arrays['history']).tolist(),
            'seed': int(saved['seed']),
            'layers': int(arrays['params'].size // solver.n),
            'source': {
                'json': str(json_path.relative_to(ROOT)),
                'json_sha256': sha256(json_path),
                'npz': str(npz_path.relative_to(ROOT)),
                'npz_sha256': sha256(npz_path),
                'stage': row['stage'] or 'initial',
            },
        })
        audit[f'{tag}{rank}'] = {
            'relative_residual': residual,
            'raw_energy': lam,
            'cached_energy': lam,
        }
        report.append((rank, frequency/1e9, float(exact[rank]), lam,
                       100*abs(frequency/1e9 - C*np.sqrt(exact[rank])/(2*np.pi*1e9))
                       / (C*np.sqrt(exact[rank])/(2*np.pi*1e9)),
                       100*residual, int(saved['seed']),
                       int(arrays['params'].size // solver.n)))
    return entries, audit, report


def main():
    rows = list(csv.DictReader(DIAGNOSTICS.open()))
    solvers = {
        'vacuum': WaveguideModeVQA(**OMODE),
        'plasma': WaveguideModeVQA(**OMODE, Ne_func=gaussian_ne(N0_GAUSS)),
    }

    figdata = json.loads(FIGDATA.read_text())
    audit = json.loads(AUDIT.read_text())
    new_audit = {k: v for k, v in audit.items() if k.startswith('x')}
    if len(new_audit) != 3:
        raise SystemExit('expected three archived extraordinary audit entries to preserve')

    for tag, solver in solvers.items():
        exact = np.linalg.eigvalsh(solver.M_dense)[:3]
        entries, tag_audit, report = transcribe(tag, select(rows, tag), solver, exact)
        figdata[tag] = entries
        new_audit.update(tag_audit)

        print(f'\n{tag}  ({2**solver.nx}x{2**solver.ny} grid, '
              f'{"N0=9e18 Gaussian" if tag == "plasma" else "no plasma"})')
        print('  k   f_VQE (GHz)   f_ref (GHz)      err (%)   resid (%)    seed  layers')
        for rank, f_vqe, lam_ex, _lam, err, resid, seed, layers in report:
            f_ref = C*np.sqrt(lam_ex)/(2*np.pi*1e9)
            print(f'  {rank}  {f_vqe:12.6f}  {f_ref:12.6f}  {err:11.4g}  {resid:9.4g}'
                  f'  {seed:6d}  {layers:5d}')

    figdata['refinement_source'] = {
        'diagnostics_csv': str(DIAGNOSTICS.relative_to(ROOT)),
        'diagnostics_sha256': sha256(DIAGNOSTICS),
        'note': ('Ordinary-mode entries transcribed from the notebook-22 accepted '
                 'refinement runs. The uniform-density sweep block is unchanged. '
                 'Extraordinary-mode data and audit entries are unchanged.'),
    }

    FIGDATA.write_text(json.dumps(figdata, indent=1))
    AUDIT.write_text(json.dumps(new_audit, indent=2))
    print(f'\nwrote {FIGDATA.relative_to(ROOT)}')
    print(f'wrote {AUDIT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
