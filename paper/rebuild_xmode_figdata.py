"""Rebuild paper/figdata/xmode_vqe.json from the deeper-circuit X-mode refinement.

The archived extraordinary-mode entries come from a four-layer run whose field
residuals would now be rejected by the solver's own validation. This script
transcribes the accepted refinement runs produced by
``paper/refine_xmode_paper.py`` in their place.

It performs no new optimisation. Fields come from the saved NPZ checkpoints, and
every transcribed quantity is recomputed from the saved state and checked
against the value recorded at run time before anything is written.

Usage (from the repository root, WSL project environment):
    ./.venv/bin/python paper/rebuild_xmode_figdata.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PAPER))

from src.xmode_tensor_vqe_waveguide import XModeTensorVQA          # noqa: E402

LX, LY = 0.015, 0.010          # waveguide cross-section [m]
SIG_X, SIG_Y = LX / 4, LY / 4  # Gaussian widths
# Paper X-mode configuration: 8 x 8 grid, B0 = 0.1 T, Gaussian peak N0_XMODE.
XMODE = dict(nx=3, ny=3, Lx=LX, Ly=LY, B0=0.1, n_layers=4)
N0_XMODE = 1.0e17


def gaussian_ne(N0, sx=SIG_X, sy=SIG_Y, Lx=LX, Ly=LY):
    """Gaussian density profile, centred, sigma = L/4 (paper Eq. 2)."""
    return lambda x, y: N0 * np.exp(-((x - Lx / 2) ** 2) / (2 * sx ** 2)
                                    - ((y - Ly / 2) ** 2) / (2 * sy ** 2))


GHZ = 2 * np.pi * 1e9
RUNS = ROOT / 'results/xmode_paper_refinement'
FIGDATA = PAPER / 'figdata/xmode_vqe.json'
AUDIT = PAPER / 'results_figures/current_residual_audit.json'
RTOL = 1e-9


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_run():
    candidates = [d for d in RUNS.iterdir()
                  if d.is_dir() and (d / 'classical_reference.json').exists()]
    if not candidates:
        raise SystemExit(f'no refinement runs under {RUNS}')
    if len(candidates) > 1:
        candidates.sort(key=lambda d: d.stat().st_mtime)
        print(f'note: {len(candidates)} runs present, using {candidates[-1].name}')
    return candidates[-1]


def main():
    run = latest_run()
    reference = json.loads((run / 'classical_reference.json').read_text())
    solver = XModeTensorVQA(**XMODE, Ne_func=gaussian_ne(N0_XMODE))

    modes, audit_entries, report = [], {}, []
    for k in range(3):
        accepted_path = run / f'k{k}_accepted.json'
        if not accepted_path.exists():
            raise SystemExit(f'mode k={k} has no accepted run in {run.name}; '
                             'refinement is incomplete, nothing written')
        record = json.loads(accepted_path.read_text())
        # The accepted record is a copy of one attempt; the state vector lives
        # beside that attempt's own JSON, not beside the copy.
        attempt_json = run / f'k{k}_attempt_{int(record["attempt"]):03d}.json'
        npz_path = attempt_json.with_suffix('.npz')
        if not npz_path.exists():
            raise SystemExit(f'k={k}: accepted record names attempt '
                             f'{record["attempt"]} but {npz_path.name} is missing')
        arrays = np.load(npz_path, allow_pickle=False)
        psi = np.asarray(arrays['psi'])
        psi = psi / np.linalg.norm(psi)
        omega = float(record['omega'])

        # ---- recompute everything from the saved state --------------------
        diagnostics = solver.solution_diagnostics(omega, psi)
        residual = float(diagnostics['relative_residual'])
        gauge = float(diagnostics['gauge_overlap'])

        reference_mode = reference['modes'][k]
        psi_reference = (np.array(reference_mode['psi_re'])
                         + 1j*np.array(reference_mode['psi_im']))
        psi_reference = psi_reference / np.linalg.norm(psi_reference)
        overlap = float(abs(np.vdot(psi_reference, psi)))
        f_vqe = omega / GHZ
        f_classical = float(reference_mode['f_GHz'])
        error = 100*abs(f_vqe - f_classical)/f_classical

        for name, got, want in (
            ('field_residual_pct', 100*residual, float(record['field_residual_pct'])),
            ('frequency_error_pct', error, float(record['frequency_error_pct'])),
            ('state_overlap', overlap, float(record['state_overlap'])),
            ('f_GHz', f_vqe, float(record['f_GHz'])),
        ):
            if not np.isclose(got, want, rtol=RTOL, atol=0):
                raise SystemExit(f'k={k}: {name} mismatch — recomputed {got!r} '
                                 f'vs recorded {want!r}')
        if residual > 0.01 or gauge > 0.001:
            raise SystemExit(f'k={k}: run does not meet the acceptance criteria '
                             f'(residual {residual:.3g}, gauge {gauge:.3g})')

        modes.append({
            'k': k,
            'f_classical': f_classical,
            'f_vqe': f_vqe,
            'f_vacuum': float(solver.vacuum_cutoff_seed(k)/GHZ),
            'psi_re': np.real(psi).tolist(),
            'psi_im': np.imag(psi).tolist(),
            'overlap': overlap,
            'effective_layers': int(record['effective_layers']),
            'seed': int(record['seed']),
            'source': {
                'json': str(attempt_json.relative_to(ROOT)),
                'json_sha256': sha256(attempt_json),
                'npz': str(npz_path.relative_to(ROOT)),
                'npz_sha256': sha256(npz_path),
                'met_target': bool(record.get('met_target', True)),
                'target_residual_pct': record.get('target_residual_pct'),
            },
        })
        audit_entries[f'x{k}'] = {
            'omega': omega,
            'raw_energy': float(diagnostics.get('raw_energy', float('nan'))),
            'relative_residual': residual,
            'rayleigh_selfconsistency': float(
                diagnostics.get('rayleigh_selfconsistency', float('nan'))),
            'gauge_overlap': gauge,
            'validation_backend': 'statevector',
        }
        report.append((k, f_classical, f_vqe, error, 100*residual, overlap,
                       record['effective_layers'], record['seed']))

    figdata = {'modes': modes,
               'refinement_source': {
                   'run': str(run.relative_to(ROOT)),
                   'note': ('Transcribed from the deeper-circuit refinement at the '
                            'paper configuration. Excited modes still deflate '
                            'against exact lower eigenvectors.')}}
    FIGDATA.write_text(json.dumps(figdata, indent=1))

    audit = json.loads(AUDIT.read_text())
    audit.update(audit_entries)
    AUDIT.write_text(json.dumps(audit, indent=2))

    print(f'run: {run.relative_to(ROOT)}')
    print('  k   f_ref (GHz)   f_VQE (GHz)      err (%)   resid (%)   overlap   layers    seed')
    for k, ref, vqe, err, resid, overlap, layers, seed in report:
        print(f'  {k}  {ref:12.6f}  {vqe:12.6f}  {err:11.4g}  {resid:9.4g}'
              f'  {overlap:8.6f}  {layers:6d}  {seed:6d}')
    print(f'\nwrote {FIGDATA.relative_to(ROOT)}')
    print(f'wrote {AUDIT.relative_to(ROOT)}')
    vmax = max(np.abs(np.array(m['psi_re'])).max() for m in modes)
    print(f'\nextraordinary_real_fields shared scale: [-{vmax:.3f}, {vmax:.3f}]')


if __name__ == '__main__':
    main()
