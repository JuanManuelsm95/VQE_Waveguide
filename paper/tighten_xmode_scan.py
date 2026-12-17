"""Re-run the three X density-scan points of Fig. 5 with the outer bisection
tightened, so their frequency errors measure the variational solve instead of
the width of the bracket.

Why. The scan was produced by `scripts/refine_density_vqe.py` with
`solve_xmode_vqe(..., tol=1e-4)`, a half-bracket of 5e-3 %. The three recorded
errors are 1.46e-3, 1.14e-4 and 2.62e-3 % -- all below that, so none of them is
resolved. After Table 1's X rows were tightened to 1e-7 the worst scan error
became 17x the Table 1 bound on *deeper* circuits, which reads as the scan
being worse when it is only less well measured.

What is held fixed. Everything except the two tolerances: the same
`NearCutoffXSweepVQA` subclass (guarded lower bracket, VQE warm start), the
same depth, seed, `maxiter_inner`, `n_restarts`, density, operator, bracket
margins and acceptance test, every one read from the archived accepted record
rather than retyped. The classical reference is re-converged at 1e-12 (the
archive used 1e-10; at these errors the reference was never the limit, unlike
the Table 1 case, so this is for consistency rather than necessity).

These are therefore NEW runs: tightening the bracket moves the frequency at
which the final inner solve happens, so the optimum and its residual change
too, exactly as they did for Table 1.

Usage:
    ./.venv/bin/python paper/tighten_xmode_scan.py
    ./.venv/bin/python paper/tighten_xmode_scan.py --tol 1e-7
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

from scripts.refine_density_vqe import (  # noqa: E402
    NearCutoffXSweepVQA, profile, vacuum_start,
)

GHZ = 2 * np.pi * 1e9
B0 = 0.1
NX = NY = 3
LX, LY = 0.015, 0.010
REF_TOL = 1e-12          # classical self-consistent reference; its own
                         # half-bracket is 5e-11 %, still 600x below the
                         # ~3e-8 % variational errors being measured
TIGHT_TOL = 1e-7         # outer bisection; the scan ran at 1e-4
MAX_ITER = 70            # enough halvings to reach 1e-11 from a 6.5% bracket
SCAN = (ROOT / "results" / "22_plasma_parameter_sweeps" / "7162025d6a0a"
        / "shared_density" / "131ecb26fe68")
MODULES = ("xmode_tensor_vqe_waveguide.py", "coldplasma_vqe_waveguide.py")


def source_hashes():
    out = {}
    for name in MODULES:
        out[name] = hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest()
    for name in ("plasma_sweep_statevector.py", "refine_density_vqe.py"):
        out[name] = hashlib.sha256(
            (ROOT / "scripts" / name).read_bytes()).hexdigest()
    return out


def archived_config():
    """The configuration of each accepted scan point, read from its record."""
    cfg = {}
    for rank in (0, 1, 2):
        path = (SCAN / "targeted_refinement" / f"X_mode{rank}_near_cutoff"
                / "accepted.json")
        j = json.loads(path.read_text())
        hist = j["frozen_history"]
        observed = (abs(hist[-1]["omega"] - hist[-2]["omega"])
                    / hist[-1]["omega"]) if len(hist) > 1 else float("nan")
        cfg[rank] = {
            "density": j["parameter"],
            "point": j["point"],
            "layers_base": j["layers_base"],
            "effective_layers": j["layers_base"] + rank,
            "maxiter_inner": j["maxiter_inner"],
            "n_restarts": j["n_restarts"],
            "seed": j["seed"],
            "bracket_margins": j["bracket_margins"],
            "initial_state": j["initial_state"],
            "archived_f_GHz": j["f_GHz"],
            "archived_reference_GHz": j["target"]["reference_GHz"],
            "archived_error_pct": j["frequency_error_pct"],
            "archived_residual_pct": j["field_residual_pct"],
            "archived_squared_overlap": j["squared_overlap"],
            "archived_bisection_steps": len(hist),
            "archived_half_bracket_pct_rule": 100 * 0.5 * 1e-4,
            "archived_half_bracket_pct_observed": 100 * observed,
            "archived_seconds": j["seconds"],
        }
    return cfg


def config_digest(tol, archived):
    payload = json.dumps({"tol": tol, "ref_tol": REF_TOL, "B0": B0,
                          "nx": NX, "ny": NY, "Lx": LX, "Ly": LY,
                          "archived": archived,
                          "source_hashes": source_hashes()},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def solver_for(rank, cfg_rank):
    """Exactly the construction `x_near_cutoff` uses, warm start included."""
    depth = cfg_rank["layers_base"]
    params0 = vacuum_start(SCAN, rank, depth)
    return NearCutoffXSweepVQA(NX, NY, n_layers=depth,
                               Ne_func=profile(cfg_rank["density"]),
                               B0=B0, initial_params=params0)


def converged_reference(rank, cfg_rank, destination):
    cache = destination / f"k{rank}_reference.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return d, np.array(d["psi_re"]) + 1j * np.array(d["psi_im"])
    s = solver_for(rank, cfg_rank)
    omega, psi, _ = s.solve_xmode(rank, tol=REF_TOL, max_iter=400, verbose=False)
    psi = psi / np.linalg.norm(psi)
    d = {"rank": rank, "omega": float(omega), "f_GHz": float(omega / GHZ),
         "bisection_tol": REF_TOL,
         "psi_re": np.real(psi).tolist(), "psi_im": np.imag(psi).tolist()}
    cache.write_text(json.dumps(d, indent=1))
    return d, psi


def run_mode(rank, cfg, destination, tol, log):
    record_path = destination / f"k{rank}.json"
    if record_path.exists():
        return json.loads(record_path.read_text())

    c = cfg[rank]
    ref, psi_ref = converged_reference(rank, c, destination)
    log(f"k={rank}: converged reference {ref['f_GHz']:.12f} GHz "
        f"(archived {c['archived_reference_GHz']:.12f}, shift "
        f"{1e6*abs(ref['f_GHz']-c['archived_reference_GHz']):.3f} kHz)")

    solver = solver_for(rank, c)
    started = time.time()
    record = {"rank": rank, "outer_tol": tol, "reference_tol": REF_TOL,
              "f_reference_GHz": ref["f_GHz"], **c}
    try:
        omega, psi, history, params = solver.solve_xmode_vqe(
            rank, tol=tol, max_iter=MAX_ITER, maxiter_inner=c["maxiter_inner"],
            n_restarts=c["n_restarts"], seed=c["seed"], verbose=False,
            residual_tol=0.01, overlap_tol=0.001)
    except RuntimeError as exc:
        record.update({"status": "failed", "reason": str(exc),
                       "seconds": time.time() - started,
                       "frozen_history": solver.frozen_history,
                       "diagnostics": getattr(solver, "last_xmode_diagnostics",
                                              None)})
        record_path.write_text(json.dumps(record, indent=1))
        log(f"k={rank}: FAILED after {record['seconds']:.0f} s -- {exc}")
        return record

    diag = solver.solution_diagnostics(omega, psi)
    f_vqe = omega / GHZ
    omegas = np.asarray(history, float).ravel()
    observed = (abs(omegas[-1] - omegas[-2]) / omegas[-1]
                if omegas.size > 1 else float("nan"))
    record.update({
        "status": "accepted",
        "omega": float(omega),
        "f_GHz": float(f_vqe),
        "frequency_error_pct": float(100 * abs(f_vqe - ref["f_GHz"])
                                     / ref["f_GHz"]),
        "field_residual_pct": float(100 * diag["relative_residual"]),
        "gauge_overlap": float(diag["gauge_overlap"]),
        "squared_overlap": float(abs(np.vdot(psi_ref,
                                             psi / np.linalg.norm(psi))) ** 2),
        "rayleigh_selfconsistency": float(diag["rayleigh_selfconsistency"]),
        "n_parameters": int(params.size),
        "bisection_steps": int(omegas.size),
        "half_bracket_pct_rule": 100 * 0.5 * tol,
        "half_bracket_pct_observed": 100 * observed,
        "selected_bracket_margin": getattr(solver, "selected_bracket_margin",
                                           None),
        "frozen_history": solver.frozen_history,
        "seconds": time.time() - started,
    })
    np.savez(record_path.with_suffix(".npz"), psi=psi, params=params,
             history=omegas)
    record_path.write_text(json.dumps(record, indent=1))
    log(f"k={rank}: f={f_vqe:.12f} GHz  err={record['frequency_error_pct']:.3e}%"
        f"  resid={record['field_residual_pct']:.6f}%"
        f"  steps={record['bisection_steps']}  {record['seconds']:.0f} s")
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=TIGHT_TOL,
                    help="outer bisection relative bracket tolerance")
    args = ap.parse_args()

    cfg = archived_config()
    digest = config_digest(args.tol, cfg)
    destination = ROOT / "results" / "xmode_scan_tight_bisection" / digest
    destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / "run.log"

    def log(message):
        print(message, flush=True)
        with log_path.open("a") as fh:
            fh.write(message + "\n")

    (destination / "metadata.json").write_text(json.dumps({
        "purpose": "the three Fig. 5 X density-scan points with the outer "
                   "bisection tightened from 1e-4 to %g, and the classical "
                   "reference converged at %g" % (args.tol, REF_TOL),
        "config": {"nx": NX, "ny": NY, "Lx": LX, "Ly": LY, "B0": B0,
                   "profile": "gaussian, sigma = L/4, Eq. (4)",
                   "outer_tol": args.tol, "reference_tol": REF_TOL,
                   "max_iter": MAX_ITER},
        "archived_run": str((SCAN / "targeted_refinement").relative_to(ROOT)),
        "archived_config_per_mode": cfg,
        "solver_class": "scripts.refine_density_vqe.NearCutoffXSweepVQA",
        "gradient": "exact statevector adjoint",
        "initial_state": "previously accepted vacuum VQE, zero-angle identity "
                         "extension, unchanged from the archived run",
        "deflation": "exact lower eigenvectors, unchanged from the archived run",
        "changed_vs_archive": "outer bisection tolerance and reference "
                              "tolerance only; depth, seed, maxiter_inner, "
                              "n_restarts, density, warm start, bracket "
                              "margins and acceptance unchanged",
        "source_hashes": source_hashes(),
        "python": sys.version,
        "numpy": np.__version__,
    }, indent=1))

    log(f"destination {destination.relative_to(ROOT)}")
    log(f"outer tol {args.tol:g} (scan ran at 1e-4), half-bracket "
        f"{100*0.5*args.tol:.2e}%, reference tol {REF_TOL:g}\n")

    records = [run_mode(rank, cfg, destination, args.tol, log)
               for rank in (0, 1, 2)]

    log("\n" + "=" * 104)
    log("FIG. 5 X SCAN POINTS -- archived (outer tol 1e-4) vs tightened "
        f"(outer tol {args.tol:g})")
    log("=" * 104)
    head = (f'{"k":>2s} {"N0 [m^-3]":>11s} {"reference GHz":>16s} '
            f'{"VQE GHz":>16s} {"error %":>11s} {"resid %":>10s} '
            f'{"x half-bracket":>15s} {"steps":>6s}')
    log(head)
    for rank in (0, 1, 2):
        c = cfg[rank]
        log(f'{rank:2d} {c["density"]:11.3e} {c["archived_reference_GHz"]:16.9f} '
            f'{c["archived_f_GHz"]:16.9f} {c["archived_error_pct"]:11.4e} '
            f'{c["archived_residual_pct"]:10.6f} '
            f'{c["archived_error_pct"]/c["archived_half_bracket_pct_rule"]:15.3f} '
            f'{c["archived_bisection_steps"]:6d}   archived')
        r = records[rank]
        if r.get("status") == "accepted":
            log(f'{rank:2d} {c["density"]:11.3e} {r["f_reference_GHz"]:16.9f} '
                f'{r["f_GHz"]:16.9f} {r["frequency_error_pct"]:11.4e} '
                f'{r["field_residual_pct"]:10.6f} '
                f'{r["frequency_error_pct"]/r["half_bracket_pct_rule"]:15.1f} '
                f'{r["bisection_steps"]:6d}   TIGHTENED')
        else:
            log(f'{rank:2d} FAILED: {r.get("reason")}')

    ok = [r for r in records if r.get("status") == "accepted"]
    if len(ok) == 3:
        log("")
        log("improvement factors, archived -> tightened:")
        for rank in (0, 1, 2):
            a = cfg[rank]["archived_error_pct"]
            t = records[rank]["frequency_error_pct"]
            log(f"  k={rank}: {a:.4e} % -> {t:.4e} %   ({a/t:.0f}x)")
        log("")
        log(f'largest tightened scan error {max(r["frequency_error_pct"] for r in ok):.4e} %')
        log(f'largest tightened scan residual {max(r["field_residual_pct"] for r in ok):.6f} %')
        log(f'total {sum(r["seconds"] for r in ok)/60:.1f} min')


if __name__ == "__main__":
    main()
