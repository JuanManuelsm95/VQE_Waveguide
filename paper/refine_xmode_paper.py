"""Deeper-circuit X-mode refinement at the paper's configuration.

The Section 4 extraordinary-mode numbers come from an archived run at four base
ansatz layers whose field residuals (2.920, 1.865, 0.433)% predate the current
validation and would now be rejected: two of three exceed the 1% tolerance.

This script reruns the same solver, the same operator and the same
configuration -- 8x8 grid, B0 = 0.1 T, N0 = 1e17 m^-3, Gaussian profile -- at
increasing ansatz depth until each mode is accepted by the solver's own
criteria, which require relative field residual <= residual_tol and gauge
overlap <= overlap_tol. Acceptance is therefore the criterion; nothing here
relaxes it.

Every attempt, successful or not, is checkpointed and the run resumes from the
checkpoints, so interrupted work is not lost and failures stay as evidence.
Excited modes still deflate against exact lower eigenvectors, exactly as the
archived run did; that classical assistance is unchanged by this refinement.

Usage (from the repository root, WSL project environment):
    ./.venv/bin/python paper/refine_xmode_paper.py [--max-depth N] [--only K]
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'paper'))

from src.xmode_tensor_vqe_waveguide import XModeTensorVQA          # noqa: E402
from scripts.plasma_sweep_statevector import AdjointXSweepVQA      # noqa: E402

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
OUT = ROOT / 'results/xmode_paper_refinement'

# Archived Section 4 values, used only as a sanity check on the references.
ARCHIVED_REFERENCE_GHZ = [10.135510, 15.025500, 17.971685]

# AdjointXSweepVQA overrides only the frozen-omega inner solve, replacing
# finite-difference L-BFGS-B with analytic adjoint statevector gradients. The
# operator, the realification, the exact-lower-eigenvector deflation, the outer
# bisection and the final acceptance test are all inherited unchanged. An
# initial native run at eight layers was rejected at 4.28% -- worse than the
# archived four-layer run -- because finite-difference gradients degrade as the
# parameter count grows, so depth alone does not help without exact gradients.
SOLVERS = {'adjoint': AdjointXSweepVQA, 'native': XModeTensorVQA}

# (base layers, inner iteration budget, restarts). Escalates until accepted.
SCHEDULE = [
    (8,   600, 3),
    (12,  800, 3),
    (16,  800, 4),
    (20, 1000, 4),
    (24, 1200, 5),
    (28, 1200, 5),
]
SEEDS_PER_STEP = 3
BASE_SEED = 70000


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, default=lambda o: (
        o.item() if isinstance(o, np.generic) else o.tolist())))


def config_digest(solver_name, min_depth, target_residual, seeds):
    blob = json.dumps({'XMODE': XMODE, 'N0': N0_XMODE, 'schedule': SCHEDULE,
                       'seeds_per_step': seeds, 'base_seed': BASE_SEED,
                       'solver': solver_name, 'min_depth': min_depth,
                       'target_residual': target_residual},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def classical_references(destination):
    """Exact self-consistent references; cached, and checked against the draft."""
    cache = destination / 'classical_reference.json'
    if cache.exists():
        return json.loads(cache.read_text())
    solver = XModeTensorVQA(**XMODE, Ne_func=gaussian_ne(N0_XMODE))
    modes = []
    for k in range(3):
        omega, psi, _ = solver.solve_xmode(k, verbose=False)
        modes.append({'k': k, 'omega': float(omega), 'f_GHz': float(omega/GHZ),
                      'psi_re': np.real(psi).tolist(),
                      'psi_im': np.imag(psi).tolist()})
    for k, mode in enumerate(modes):
        drift = abs(mode['f_GHz'] - ARCHIVED_REFERENCE_GHZ[k])
        if drift > 1e-4:
            raise SystemExit(
                f'classical reference for k={k} is {mode["f_GHz"]:.6f} GHz but the '
                f'draft records {ARCHIVED_REFERENCE_GHZ[k]:.6f} GHz. The operator or '
                'configuration has changed; stop and investigate before refining.')
    dump(cache, {'modes': modes, 'archived_reference_GHz': ARCHIVED_REFERENCE_GHZ})
    return json.loads(cache.read_text())


def attempt(destination, k, index, depth, maxiter_inner, restarts, seed,
            reference, solver_class, solver_name):
    record_path = destination / f'k{k}_attempt_{index:03d}.json'
    if record_path.exists():
        return json.loads(record_path.read_text())

    solver = solver_class(**{**XMODE, 'n_layers': depth},
                          Ne_func=gaussian_ne(N0_XMODE))
    started = time.time()
    record = {'k': k, 'attempt': index, 'base_layers': depth,
              'effective_layers': depth + k, 'maxiter_inner': maxiter_inner,
              'n_restarts': restarts, 'seed': seed, 'solver': solver_name}
    try:
        omega, psi, history, params = solver.solve_xmode_vqe(
            k, seed=seed, verbose=False,
            maxiter_inner=maxiter_inner, n_restarts=restarts)
    except RuntimeError as exc:
        diagnostics = getattr(solver, 'last_xmode_diagnostics', None)
        record.update({'status': 'failed', 'reason': str(exc),
                       'seconds': time.time() - started,
                       'diagnostics': diagnostics})
        dump(record_path, record)
        return record

    psi_reference = (np.array(reference['psi_re']) + 1j*np.array(reference['psi_im']))
    psi_reference = psi_reference / np.linalg.norm(psi_reference)
    overlap = abs(np.vdot(psi_reference, psi/np.linalg.norm(psi)))
    diagnostics = solver.last_xmode_diagnostics
    f_vqe = omega / GHZ
    record.update({
        'status': 'accepted',
        'omega': float(omega),
        'f_GHz': float(f_vqe),
        'f_reference_GHz': reference['f_GHz'],
        'frequency_error_pct': float(100*abs(f_vqe - reference['f_GHz'])
                                     / reference['f_GHz']),
        'field_residual_pct': float(100*diagnostics['relative_residual']),
        'gauge_overlap': float(diagnostics['gauge_overlap']),
        'rayleigh_selfconsistency': float(diagnostics.get('rayleigh_selfconsistency',
                                                          float('nan'))),
        'state_overlap': float(overlap),
        'n_parameters': int(params.size),
        'bisection_steps': len(history),
        'seconds': time.time() - started,
    })
    np.savez(record_path.with_suffix('.npz'), psi=psi, params=params,
             history=np.asarray(history, float))
    dump(record_path, record)
    return record


def refine(destination, k, reference, max_depth, log, solver_class, solver_name,
           min_depth=0, target_residual=None, seeds=SEEDS_PER_STEP):
    """Escalate depth until a run is accepted AND meets the working target.

    The solver's own gate (residual <= 1%, gauge overlap <= 1e-3) is necessary
    but, at this configuration, modes can scrape past it. ``target_residual``
    is a stricter, pre-specified working threshold, so the reported run is not
    simply the first one that barely passed. If the schedule is exhausted
    without meeting the target, the best accepted run is returned and flagged,
    rather than silently presented as if it had met the target.
    """
    accepted_path = destination / f'k{k}_accepted.json'
    if accepted_path.exists():
        log(f'  k={k}: already accepted (cached)')
        return json.loads(accepted_path.read_text())

    index, best = 0, None
    for depth, maxiter_inner, restarts in SCHEDULE:
        if depth > max_depth or depth < min_depth:
            continue
        for step in range(seeds):
            index += 1
            seed = BASE_SEED + 1000*k + 10*depth + step
            record = attempt(destination, k, index, depth, maxiter_inner,
                             restarts, seed, reference, solver_class, solver_name)
            if record['status'] == 'accepted':
                residual = float(record['field_residual_pct'])
                if best is None or residual < float(best['field_residual_pct']):
                    best = record
                met = target_residual is None or residual <= target_residual
                log(f'  k={k} attempt {index:3d} depth {depth:2d} seed {seed}: '
                    f'{"ACCEPTED" if met else "accepted (above target)"} '
                    f'f={record["f_GHz"]:.6f} GHz '
                    f'err={record["frequency_error_pct"]:.4g}% '
                    f'resid={residual:.4g}% [{record["seconds"]:.0f}s]')
                if met:
                    record['met_target'] = True
                    record['target_residual_pct'] = target_residual
                    dump(accepted_path, record)
                    return record
                continue
            residual = (record.get('diagnostics') or {}).get('relative_residual')
            shown = f'{100*residual:.3g}%' if residual is not None else 'n/a'
            log(f'  k={k} attempt {index:3d} depth {depth:2d} seed {seed}: '
                f'rejected resid={shown} [{record["seconds"]:.0f}s]')

    if best is not None:
        log(f'  k={k}: target {target_residual}% NOT met within the schedule; '
            f'best accepted run is {float(best["field_residual_pct"]):.4g}%')
        best = dict(best, met_target=False, target_residual_pct=target_residual)
        dump(accepted_path, best)
        return best
    log(f'  k={k}: NOT ACCEPTED within the schedule (max depth {max_depth})')
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-depth', type=int, default=28)
    parser.add_argument('--only', type=int, default=None,
                        help='refine a single mode index')
    parser.add_argument('--solver', choices=sorted(SOLVERS), default='adjoint',
                        help='adjoint uses analytic statevector gradients for the '
                             'frozen-omega solve; native uses finite differences')
    parser.add_argument('--min-depth', type=int, default=0,
                        help='skip schedule steps shallower than this')
    parser.add_argument('--target-residual', type=float, default=None,
                        help='stricter working threshold in percent; escalate '
                             'until a run meets it rather than stopping at the '
                             "first run past the solver's own 1%% gate")
    parser.add_argument('--seeds', type=int, default=SEEDS_PER_STEP,
                        help='random starts tried at each depth; seed variance '
                             'dominates the depth trend at this configuration')
    args = parser.parse_args()
    solver_class = SOLVERS[args.solver]

    destination = OUT / config_digest(args.solver, args.min_depth,
                                      args.target_residual, args.seeds)
    destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / 'run.log'

    def log(message):
        print(message, flush=True)
        with log_path.open('a') as handle:
            handle.write(message + '\n')

    log(f'=== X-mode paper refinement :: {datetime.now(timezone.utc).isoformat()} ===')
    log(f'destination: {destination.relative_to(ROOT)}')
    log(f'solver: {solver_class.__name__} '
        f'({"exact adjoint gradients" if args.solver == "adjoint" else "finite differences"}), '
        f'max depth {args.max_depth}')

    metadata = {
        'config': {**XMODE, 'N0': N0_XMODE, 'profile': 'gaussian, sigma = L/4'},
        'schedule': SCHEDULE, 'seeds_per_step': SEEDS_PER_STEP,
        'base_seed': BASE_SEED, 'max_depth': args.max_depth,
        'solver': args.solver,
        'solver_class': f'{solver_class.__module__}.{solver_class.__name__}',
        'gradient': ('exact statevector adjoint' if args.solver == 'adjoint'
                     else 'finite difference'),
        'acceptance': ('solver defaults: relative field residual <= 1% and gauge '
                       'overlap <= 1e-3, enforced inside solve_xmode_vqe'),
        'deflation': 'exact lower eigenvectors, unchanged from the archived run',
        'source_hashes': {
            name: sha256_file(ROOT / 'src' / name) for name in
            ('xmode_tensor_vqe_waveguide.py', 'coldplasma_vqe_waveguide.py',
             'pinn_warmstart_vqe.py')},
        'python': sys.version, 'numpy': np.__version__,
        'platform': platform.platform(),
    }
    dump(destination / 'metadata.json', metadata)

    reference = classical_references(destination)
    log('classical references (GHz): '
        + ', '.join(f'{m["f_GHz"]:.6f}' for m in reference['modes']))

    results = {}
    for k in range(3):
        if args.only is not None and k != args.only:
            continue
        log(f'mode k={k}')
        results[k] = refine(destination, k, reference['modes'][k],
                            args.max_depth, log, solver_class, args.solver,
                            min_depth=args.min_depth,
                            target_residual=args.target_residual,
                            seeds=args.seeds)

    log('--- summary ---')
    for k, record in sorted(results.items()):
        if record is None:
            log(f'  k={k}: not accepted')
            continue
        flag = '' if record.get('met_target', True) else '  [ABOVE TARGET]'
        log(f'  k={k}: f={record["f_GHz"]:.6f} GHz  '
            f'err={record["frequency_error_pct"]:.4g}%  '
            f'resid={record["field_residual_pct"]:.4g}%  '
            f'overlap={record["state_overlap"]:.6f}  '
            f'layers={record["effective_layers"]}  seed={record["seed"]}{flag}')


if __name__ == '__main__':
    main()
