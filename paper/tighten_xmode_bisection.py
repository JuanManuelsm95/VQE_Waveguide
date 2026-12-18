"""Re-derive the Table 1 X modes with a tightened outer bisection.

Two defects in the X rows as first reported motivate this, both found by
checking them against the run archives:

1. The Sec. 3.3 stopping rule, (w_u - w_l)/w_u < 5e-4, resolves the frequency
   only to +-2.5e-4 relative (+-0.025%). The reported X frequency errors are
   0.0135%, 0.0036% and 0.0088% -- all BELOW that, so they measure where the
   bracket midpoint landed rather than the variational accuracy.
2. The archived classical references were produced at the solver default
   bisection tol=1e-5 and printed to eight significant figures; converging them
   moves two of the three printed frequency errors.

This script fixes both: the reference is converged at REF_TOL, and the VQE
outer loop runs at TIGHT_TOL, 500x tighter than the paper's rule, so the
half-bracket resolution (5e-7 relative = 5e-5 %) sits well below any error
worth reporting.

Everything else is held fixed at the archived value -- depth, seed,
maxiter_inner, n_restarts, solver class, operator, realification, deflation and
acceptance test -- and is READ FROM THE ARCHIVE rather than retyped, so the
only deliberate change is the outer tolerance.

A tighter bracket means a different final midpoint, hence a different H(omega),
a different optimum and a different residual. These are therefore NEW runs at
the same seeds, not a refinement of the archived states, and a mode may come
back worse: the per-start residual spread at this configuration is 0.3-8.3%.
Each mode is checkpointed, so a regression is evidence rather than a lost run.

    ./.venv/bin/python paper/tighten_xmode_bisection.py
    ./.venv/bin/python paper/tighten_xmode_bisection.py --tol 1e-7
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

LX, LY = 0.015, 0.010                                  # guide cross-section [m]
XREFINE = ROOT / "results/xmode_paper_refinement/f61d1e85d041"   # Table 1 X runs


def gaussian_Ne(N0):
    """Gaussian density profile, centred, sigma = L/4 (paper Eq. 2)."""
    return lambda x, y: N0 * np.exp(-(x - LX / 2) ** 2 / (2 * (LX / 4) ** 2)
                                    - (y - LY / 2) ** 2 / (2 * (LY / 4) ** 2))


GHZ = 2 * np.pi * 1e9
N0_XMODE = 1e17
B0 = 0.1
NX = NY = 3
REF_TOL = 1e-12          # converged classical self-consistent reference
TIGHT_TOL = 1e-6         # outer bisection; the paper's rule is 5e-4
MAX_ITER = 40            # enough halvings to reach TIGHT_TOL
MODULES = ("xmode_tensor_vqe_waveguide.py", "coldplasma_vqe_waveguide.py")


def source_hashes():
    out = {}
    for name in MODULES:
        out[name] = hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest()
    script = ROOT / "scripts" / "plasma_sweep_statevector.py"
    out["plasma_sweep_statevector.py"] = hashlib.sha256(script.read_bytes()).hexdigest()
    return out


def config_digest(tol, archived):
    payload = json.dumps({"tol": tol, "ref_tol": REF_TOL, "N0": N0_XMODE,
                          "B0": B0, "nx": NX, "ny": NY, "Lx": LX, "Ly": LY,
                          "archived": archived,
                          "source_hashes": source_hashes()},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def archived_config():
    """The configuration of each accepted Table 1 run, read from its record."""
    cfg = {}
    for k in (0, 1, 2):
        j = json.loads((XREFINE / f"k{k}_accepted.json").read_text())
        cfg[k] = {"base_layers": j["base_layers"],
                  "maxiter_inner": j["maxiter_inner"],
                  "n_restarts": j["n_restarts"],
                  "seed": j["seed"],
                  "archived_f_GHz": j["f_GHz"],
                  "archived_reference_GHz": j["f_reference_GHz"],
                  "archived_error_pct": j["frequency_error_pct"],
                  "archived_residual_pct": j["field_residual_pct"],
                  "archived_overlap": j["state_overlap"],
                  "archived_bisection_steps": j["bisection_steps"]}
    return cfg


def solver_for(depth):
    from plasma_sweep_statevector import AdjointXSweepVQA
    return AdjointXSweepVQA(nx=NX, ny=NY, Lx=LX, Ly=LY, B0=B0, n_layers=depth,
                            Ne_func=gaussian_Ne(N0_XMODE))


def converged_reference(k, destination):
    """Classical self-consistent reference at REF_TOL, with its eigenvector."""
    cache = destination / f"k{k}_reference.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return d, np.array(d["psi_re"]) + 1j * np.array(d["psi_im"])
    s = solver_for(4)
    omega, psi, _ = s.solve_xmode(k=k, tol=REF_TOL, max_iter=400, verbose=False)
    psi = psi / np.linalg.norm(psi)
    d = {"k": k, "omega": float(omega), "f_GHz": float(omega / GHZ),
         "bisection_tol": REF_TOL,
         "psi_re": np.real(psi).tolist(), "psi_im": np.imag(psi).tolist()}
    cache.write_text(json.dumps(d, indent=1))
    return d, psi


def run_mode(k, cfg, destination, tol, log):
    record_path = destination / f"k{k}.json"
    if record_path.exists():
        return json.loads(record_path.read_text())

    ref, psi_ref = converged_reference(k, destination)
    c = cfg[k]
    log(f"k={k}: converged reference {ref['f_GHz']:.12f} GHz "
        f"(archived {c['archived_reference_GHz']:.12f}, "
        f"shift {1e6*abs(ref['f_GHz']-c['archived_reference_GHz']):.3f} kHz)")

    solver = solver_for(c["base_layers"])
    started = time.time()
    record = {"k": k, "outer_tol": tol, "reference_tol": REF_TOL,
              "f_reference_GHz": ref["f_GHz"], **c}
    try:
        omega, psi, history, params = solver.solve_xmode_vqe(
            k, seed=c["seed"], verbose=False, tol=tol, max_iter=MAX_ITER,
            maxiter_inner=c["maxiter_inner"], n_restarts=c["n_restarts"])
    except RuntimeError as exc:
        record.update({"status": "failed", "reason": str(exc),
                       "seconds": time.time() - started,
                       "diagnostics": getattr(solver, "last_xmode_diagnostics", None)})
        record_path.write_text(json.dumps(record, indent=1))
        log(f"k={k}: FAILED after {record['seconds']:.0f} s -- {exc}")
        return record

    diag = solver.last_xmode_diagnostics
    f_vqe = omega / GHZ
    overlap = abs(np.vdot(psi_ref, psi / np.linalg.norm(psi)))
    record.update({
        "status": "accepted",
        "omega": float(omega),
        "f_GHz": float(f_vqe),
        "frequency_error_pct": float(100 * abs(f_vqe - ref["f_GHz"]) / ref["f_GHz"]),
        "field_residual_pct": float(100 * diag["relative_residual"]),
        "gauge_overlap": float(diag["gauge_overlap"]),
        "state_overlap": float(overlap),
        "n_parameters": int(params.size),
        "bisection_steps": len(history),
        "half_bracket_pct": 100 * 0.5 * tol,
        "seconds": time.time() - started,
    })
    np.savez(record_path.with_suffix(".npz"), psi=psi, params=params,
             history=np.asarray(history, float))
    record_path.write_text(json.dumps(record, indent=1))
    log(f"k={k}: f={f_vqe:.12f} GHz  err={record['frequency_error_pct']:.3e}%  "
        f"resid={record['field_residual_pct']:.4f}%  "
        f"steps={len(history)}  {record['seconds']:.0f} s")
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=TIGHT_TOL,
                    help="outer bisection relative bracket tolerance")
    args = ap.parse_args()

    cfg = archived_config()
    digest = config_digest(args.tol, cfg)
    destination = ROOT / "results" / "xmode_tight_bisection" / digest
    destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / "run.log"

    def log(message):
        print(message, flush=True)
        with log_path.open("a") as fh:
            fh.write(message + "\n")

    (destination / "metadata.json").write_text(json.dumps({
        "purpose": "Table 1 X modes with the outer bisection tightened from "
                   "5e-4 to %g, and the classical reference converged at %g"
                   % (args.tol, REF_TOL),
        "config": {"nx": NX, "ny": NY, "Lx": LX, "Ly": LY, "B0": B0,
                   "N0": N0_XMODE, "profile": "gaussian, sigma = L/4",
                   "outer_tol": args.tol, "reference_tol": REF_TOL,
                   "max_iter": MAX_ITER},
        "archived_run": str(XREFINE.relative_to(ROOT)),
        "archived_config_per_mode": cfg,
        "solver_class": "scripts.plasma_sweep_statevector.AdjointXSweepVQA",
        "gradient": "exact statevector adjoint",
        "deflation": "exact lower eigenvectors, unchanged from the archived run",
        "changed_vs_archive": "outer bisection tolerance and reference "
                              "tolerance only; depth, seed, maxiter_inner, "
                              "n_restarts and acceptance unchanged",
        "source_hashes": source_hashes(),
        "python": sys.version,
        "numpy": np.__version__,
    }, indent=1))

    log(f"destination {destination.relative_to(ROOT)}")
    log(f"outer tol {args.tol:g} (paper rule 5e-4), half-bracket "
        f"{100*0.5*args.tol:.2e}%, reference tol {REF_TOL:g}\n")

    records = [run_mode(k, cfg, destination, args.tol, log) for k in (0, 1, 2)]

    log("\n" + "=" * 100)
    log("TABLE 1 X ROWS -- archived (outer tol 5e-4) vs tightened "
        f"(outer tol {args.tol:g})")
    log("=" * 100)
    head = (f'{"k":>2s} {"reference GHz":>16s} {"VQE GHz":>16s} '
            f'{"err %":>11s} {"resid %":>9s} {"overlap":>11s} {"steps":>6s}')
    log(head)
    for k, r in enumerate(records):
        c = cfg[k]
        log(f'{k:2d} {c["archived_reference_GHz"]:16.9f} '
            f'{c["archived_f_GHz"]:16.9f} {c["archived_error_pct"]:11.3e} '
            f'{c["archived_residual_pct"]:9.4f} {c["archived_overlap"]:11.8f} '
            f'{c["archived_bisection_steps"]:6d}   archived')
        if r.get("status") == "accepted":
            log(f'{k:2d} {r["f_reference_GHz"]:16.9f} {r["f_GHz"]:16.9f} '
                f'{r["frequency_error_pct"]:11.3e} '
                f'{r["field_residual_pct"]:9.4f} {r["state_overlap"]:11.8f} '
                f'{r["bisection_steps"]:6d}   tightened')
        else:
            log(f'{k:2d} {"":16s} {"FAILED":>16s}   {r.get("reason","")[:40]}')
        log("")

    ok = [r for r in records if r.get("status") == "accepted"]
    if len(ok) == 3:
        worst_err = max(r["frequency_error_pct"] for r in ok)
        worst_res = max(r["field_residual_pct"] for r in ok)
        half = 100 * 0.5 * args.tol
        log(f"largest frequency error {worst_err:.4e} %  vs half-bracket "
            f"{half:.2e} %  ->  {worst_err/half:.1f}x the resolution")
        log(f"largest field residual  {worst_res:.4f} %  "
            f"(1% acceptance gate: {'PASS' if worst_res <= 1.0 else 'FAIL'})")
        log(f"total {sum(r['seconds'] for r in ok)/60:.1f} min")
    else:
        log(f"{len(ok)} of 3 modes accepted; nothing superseded.")


if __name__ == "__main__":
    main()
