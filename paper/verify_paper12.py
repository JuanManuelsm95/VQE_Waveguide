"""Independent recomputation of every numeric claim in Paper-12 (v12).

Rebuilds the operators from the manuscript Eqs. (1)-(13) directly, rather than
only calling the solver, so a mismatch distinguishes "the paper misstates the
discretization" from "the number was transcribed wrong".

Each claim is passed as the STRING exactly as the manuscript prints it, and the
tolerance is half a unit in its last printed place. A claim printed to six
decimals is therefore held to 5e-7, and one printed as "0.92" to 5e-3 -- no
hand-chosen tolerances, and no false alarm from the paper rounding its own
output. Where a claim is derived from two other printed numbers (a frequency
error from a reference/VQE pair), the rounding of those inputs is propagated
into the tolerance, so only a genuine inconsistency fails.

    python paper/verify_paper12.py

Parts
  A  vacuum and ordinary modes: analytic cutoffs, discrete references, Eq.(2)
  B  extraordinary modes: Stix tensor, Eq.(11) bound, self-consistent search
  C  Table 1 / scan internal arithmetic against recomputed exact references
  D  Table 1 against the recorded run archives at full precision
  E  claims about the method that the archives can confirm or contradict

Import run_all() for the notebook; it returns the list of Claim records.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

C_LIGHT = 2.99792458e8
LX, LY = 0.015, 0.010
ROOT = Path(__file__).resolve().parent.parent

SWEEP = (ROOT / "results/22_plasma_parameter_sweeps/7162025d6a0a"
                "/shared_density/131ecb26fe68")
XREFINE = ROOT / "results/xmode_paper_refinement/f61d1e85d041"


# ------------------------------------------------------------------ framework
@dataclass
class Claim:
    part: str
    label: str
    where: str
    claimed_str: Optional[str]
    claimed: Optional[float]
    got: float
    tol: Optional[float]
    unit: str

    @property
    def status(self):
        if self.claimed is None:
            return "INFO"
        return "PASS" if abs(self.got - self.claimed) <= self.tol else "FAIL"

    @property
    def deviation(self):
        if self.claimed is None or not self.tol:
            return 0.0
        return abs(self.got - self.claimed) / self.tol


def last_place_tol(s: str) -> float:
    """Half a unit in the last printed place of the claim as written."""
    s = s.strip().replace(" ", "")
    if "e" in s.lower():
        mant, _, exp = s.lower().partition("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return 0.5 * 10.0 ** (-dec) * 10.0 ** int(exp)
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10.0 ** (-dec)


CLAIMS = []


def chk(part, label, where, claimed_str, got, unit="", tol=None):
    cl = float(claimed_str) if claimed_str is not None else None
    t = tol if tol is not None else (last_place_tol(claimed_str) if claimed_str else None)
    CLAIMS.append(Claim(part, label, where, claimed_str, cl, float(got), t, unit))
    return got


# ------------------------------------------------------------------ operators
def stencil(N, dt, dirichlet):
    """Manuscript Eq. (12): tridiag(-1,2,-1)/dt^2, corner 3 (Dirichlet) or 1 (Neumann)."""
    T = (np.diag(2.0 * np.ones(N)) + np.diag(-np.ones(N - 1), 1)
         + np.diag(-np.ones(N - 1), -1))
    T[0, 0] = T[-1, -1] = 3.0 if dirichlet else 1.0
    return T / dt ** 2


def M_vacuum(nx, ny, dirichlet):
    """Manuscript Eq. (13)."""
    Nx, Ny = 2 ** nx, 2 ** ny
    return (np.kron(np.eye(Ny), stencil(Nx, LX / Nx, dirichlet))
            + np.kron(stencil(Ny, LY / Ny, dirichlet), np.eye(Nx)))


def gaussian_Ne(N0):
    """Manuscript Eq. (2)."""
    return lambda x, y: N0 * np.exp(-(x - LX / 2) ** 2 / (2 * (LX / 4) ** 2)
                                    - (y - LY / 2) ** 2 / (2 * (LY / 4) ** 2))


def spectrum(M, n_keep=6, drop_null=False):
    lam = np.sort(np.linalg.eigvalsh(M))
    if drop_null:
        lam = lam[lam > 1e-6 * max(abs(lam[-1]), 1.0)]
    f = C_LIGHT * np.sqrt(np.maximum(lam, 0.0)) / (2 * np.pi) / 1e9
    return lam[:n_keep], f[:n_keep]


def f_analytic(m, n):
    """Manuscript Eq. (6)."""
    return C_LIGHT / 2 * np.sqrt((m / LX) ** 2 + (n / LY) ** 2) / 1e9


def tensor_diagnostics(solver, omega):
    """Eigenvalues of A are 1/R and 1/L with R=S+D, L=S-D (Stix).

    Returns (largest eigenvalue over the grid, largest LOCAL anisotropy).
    The local ratio is the physically meaningful anisotropy: a global
    max/min over the grid mostly measures the density variation instead,
    because A -> I where the density vanishes.
    """
    S, D = solver.stix_SD(omega)
    return 1.0 / np.min(S - D), np.max((S + D) / (S - D))


def xsolve(N0, k, tol=1e-13):
    """Converged classical self-consistent X solve on the paper's 8x8 grid."""
    from src.xmode_tensor_vqe_waveguide import XModeTensorVQA
    s = XModeTensorVQA(nx=3, ny=3, Lx=LX, Ly=LY, B0=0.1,
                       Ne_func=gaussian_Ne(N0), n_layers=1)
    w, psi, _ = s.solve_xmode(k=k, tol=tol, max_iter=300, verbose=False)
    return s, w, psi


# -------------------------------------------------------------- run archives
def load_exact_runs(path):
    """Parse the SUMMARY block of an export_paper_density_runs.py transcript."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if re.match(r"^\d+ \| ", line.strip()):
            f = [x.strip() for x in line.split("|")]
            rows.append(dict(mode=int(f[0]), density=float(f[1]),
                             f_GHz=float(f[2]), err_pct=float(f[3]),
                             resid_pct=float(f[4]), seed=int(f[5]),
                             layers=int(f[6])))
    return rows


def load_x_accepted():
    return [json.loads((XREFINE / f"k{k}_accepted.json").read_text())
            for k in (0, 1, 2)]


TIGHT_ROOT = ROOT / "results/xmode_tight_bisection"


def load_tightened_runs():
    """Every complete tightened-bisection run, loosest tolerance first.

    Produced by paper/tighten_xmode_bisection.py. Returns a list of
    (metadata, [k0, k1, k2]); incomplete or failed runs are skipped, so
    a run still in flight is simply absent.
    """
    if not TIGHT_ROOT.is_dir():
        return []
    runs = []
    for d in sorted(TIGHT_ROOT.iterdir()):
        paths = [d / f"k{k}.json" for k in (0, 1, 2)]
        meta_path = d / "metadata.json"
        if not meta_path.exists() or not all(p.exists() for p in paths):
            continue
        records = [json.loads(p.read_text()) for p in paths]
        if all(r.get("status") == "accepted" for r in records):
            runs.append((json.loads(meta_path.read_text()), records))
    return sorted(runs, key=lambda r: -r[0]["config"]["outer_tol"])


def load_tightened():
    """The most converged complete run, or None."""
    runs = load_tightened_runs()
    return runs[-1] if runs else None


# ------------------------------------------------------------------- the run
def run_all(verbose=True):
    CLAIMS.clear()
    from src.coldplasma_vqe_waveguide import WaveguideModeVQA
    from src.xmode_tensor_vqe_waveguide import XModeTensorVQA

    # ============================================================== PART A
    P = "A  vacuum and ordinary modes"
    for m, n, name, val in [(1, 1, "TM11", "18.0153"), (2, 1, "TM21", "24.9827"),
                            (1, 2, "TM12", "31.60")]:
        chk(P, f"analytic {name} cutoff, Eq.(6)", "Sec 4.1 / Fig 1", val,
            f_analytic(m, n), "GHz")
    for m, n, name, val in [(1, 0, "TE10", "9.99"), (0, 1, "TE01", "14.99"),
                            (1, 1, "TE11", "18.02")]:
        chk(P, f"analytic {name} cutoff, Eq.(6)", "Sec 2.3 / Fig 1", val,
            f_analytic(m, n), "GHz")

    s_tm = WaveguideModeVQA(nx=4, ny=3, n_layers=1, mode_type="TM", Lx=LX, Ly=LY)
    s_te8 = WaveguideModeVQA(nx=3, ny=3, n_layers=1, mode_type="TE", Lx=LX, Ly=LY)
    chk(P, "Eq.(12-13) M_TM 16x8 reproduces the solver operator", "Eq.(12),(13)",
        "0.0", np.max(np.abs(M_vacuum(4, 3, True) - s_tm.M_dense)),
        "max abs diff", tol=1e-9)
    chk(P, "Eq.(12-13) M_TE 8x8 reproduces the solver operator", "Eq.(12),(13)",
        "0.0", np.max(np.abs(M_vacuum(3, 3, False) - s_te8.M_dense)),
        "max abs diff", tol=1e-9)

    lam_tm, f_tm = spectrum(M_vacuum(4, 3, True))
    for i, v in enumerate(["17.926444", "24.822487", "30.871285"]):
        chk(P, f"discrete vacuum TM k={i} reference", "Table 1", v, f_tm[i], "GHz")
    for i, v in enumerate(["17.926", "24.822", "30.871"]):
        chk(P, f"discrete vacuum TM k={i}, 3 dp form", "Sec 4.2", v, f_tm[i], "GHz")

    lam_te, f_te = spectrum(M_vacuum(3, 3, False), drop_null=True)
    for i, v in enumerate(["9.929", "14.893", "17.900"]):
        chk(P, f"discrete vacuum TE k={i} on the 8x8 grid", "Sec 4.3", v,
            f_te[i], "GHz")

    s9 = WaveguideModeVQA(nx=4, ny=3, n_layers=1, mode_type="TM", Lx=LX, Ly=LY,
                          Ne_func=gaussian_Ne(9e18))
    chk(P, "Eq.(2) Gaussian density reproduces the solver potential", "Eq.(2)",
        "0.0", np.max(np.abs(np.diag(s9.M_dense - M_vacuum(4, 3, True))
                             - s9.plasma_potential_flat)), "max abs diff", tol=1e-6)
    lam_g9, f_g9 = spectrum(s9.M_dense)
    for i, v in enumerate(["27.573631", "30.845277", "35.886094"]):
        chk(P, f"Gaussian O k={i} reference, N0=9e18", "Table 1", v, f_g9[i], "GHz")
    for i, v in enumerate(["27.574", "30.845", "35.886"]):
        chk(P, f"Gaussian O k={i} reference, 3 dp form", "Sec 4.2", v, f_g9[i], "GHz")
    chk(P, "lambda_1 of the Gaussian O operator at N0=9e18", "Sec 5", "333969",
        lam_g9[0], "m^-2")
    chk(P, "lambda_2 of the Gaussian O operator at N0=9e18", "Sec 5", "417922",
        lam_g9[1], "m^-2")

    s45 = WaveguideModeVQA(nx=4, ny=3, n_layers=1, mode_type="TM", Lx=LX, Ly=LY,
                           Ne_func=gaussian_Ne(4.5e18))
    _, f_g45 = spectrum(s45.M_dense)
    for i, v in enumerate(["23.408", "28.069", "33.536"]):
        chk(P, f"Gaussian O k={i} reference, N0=4.5e18", "Sec 4.2", v,
            f_g45[i], "GHz")

    chk(P, "vacuum relative gap (lam2-lam1)/lam1", "Sec 5", "0.92",
        (lam_tm[1] - lam_tm[0]) / lam_tm[0], "lambda_1")
    chk(P, "plasma relative gap at N0=9e18", "Sec 5", "0.25",
        (lam_g9[1] - lam_g9[0]) / lam_g9[0], "lambda_1")

    # ============================================================== PART B
    P = "B  extraordinary modes"
    sx = XModeTensorVQA(nx=3, ny=3, Lx=LX, Ly=LY, B0=0.1,
                        Ne_func=gaussian_Ne(1e17), n_layers=1)
    chk(P, "electron cyclotron frequency at B0=0.1 T", "Sec 4.3 / Sec 5", "2.80",
        sx.omega_c / (2 * np.pi) / 1e9, "GHz")
    chk(P, "f_p at the continuum density peak, N0=1e17", "Sec 4.3", "2.8",
        np.sqrt(sx.qe ** 2 * 1e17 / (sx.me * sx.eps0)) / (2 * np.pi) / 1e9, "GHz")
    sx0 = XModeTensorVQA(nx=3, ny=3, Lx=LX, Ly=LY, B0=0.1, plasma_density=0.0,
                         n_layers=1)
    chk(P, "Eq.(11) bound at zero density reduces to omega_c", "Sec 4.3", "0.0",
        sx0.r_cutoff() - sx.omega_c, "rad/s", tol=1e-3)

    x_ref_converged = {}
    for i, v in enumerate(["10.135510", "15.025500", "17.971685"]):
        s, w, _ = xsolve(1e17, i)
        x_ref_converged[i] = w / (2 * np.pi) / 1e9
        chk(P, f"converged self-consistent X k={i} reference, N0=1e17",
            "Table 1 / Sec 4.3", v, x_ref_converged[i], "GHz")
        if i == 0:
            maxA, aniso = tensor_diagnostics(s, w)
            chk(P, "largest eigenvalue of A at the Table 1 operating point",
                "Sec 4.3 / Sec 5", "1.11", maxA, "")
            chk(P, "largest LOCAL anisotropy there (text: a few per cent)",
                "Sec 5", None, aniso, "ratio")

    for N0, k, ref3 in [(1.35e18, 0, "12.537"), (3.60e18, 1, "19.234"),
                        (4.05e18, 2, "20.647")]:
        s, w, _ = xsolve(N0, k)
        chk(P, f"X density-scan reference k={k}, N0={N0:.2e}", "Sec 4.3", ref3,
            w / (2 * np.pi) / 1e9, "GHz")
        maxA, aniso = tensor_diagnostics(s, w)
        chk(P, f"largest eig A at scan point k={k} (text: 6-7)", "Sec 5", None,
            maxA, "")
        chk(P, f"local anisotropy at scan point k={k} (text: near 3)", "Sec 5",
            None, aniso, "ratio")

    s_hi = XModeTensorVQA(nx=3, ny=3, Lx=LX, Ly=LY, B0=0.1,
                          Ne_func=gaussian_Ne(4.05e18), n_layers=1)
    wp2_cont = s_hi.qe ** 2 * 4.05e18 / (s_hi.me * s_hi.eps0)
    f_samp = s_hi.r_cutoff() / (2 * np.pi) / 1e9
    f_cont = (0.5 * s_hi.omega_c
              + np.sqrt(0.25 * s_hi.omega_c ** 2 + wp2_cont)) / (2 * np.pi) / 1e9
    chk(P, "Eq.(11): continuum peak minus sampled peak, highest VQE density",
        "Sec 4.3", None, f_cont - f_samp, "GHz")
    chk(P, "largest sampled density as a fraction of N0, 8x8 grid", "Sec 4.3",
        None, s_hi.wp2_max / wp2_cont, "fraction")

    # ============================================================== PART C
    # Frequency errors recomputed from the CONVERGED reference and the paper's
    # printed VQE value. Tolerance propagates the rounding of that printed
    # value, so only a real inconsistency fails.
    P = "C  Table 1 and scan arithmetic"
    exact_ref = {("Vacuum TM", 0): f_tm[0], ("Vacuum TM", 1): f_tm[1],
                 ("Vacuum TM", 2): f_tm[2],
                 ("Gaussian O", 0): f_g9[0], ("Gaussian O", 1): f_g9[1],
                 ("Gaussian O", 2): f_g9[2],
                 ("Gaussian X", 0): x_ref_converged[0],
                 ("Gaussian X", 1): x_ref_converged[1],
                 ("Gaussian X", 2): x_ref_converged[2]}
    table1 = [("Vacuum TM", 0, "17.926444", "6.13e-7", 8, 8),
              ("Vacuum TM", 1, "24.822487", "2.75e-7", 9, 8),
              ("Vacuum TM", 2, "30.871285", "1.94e-8", 10, 8),
              ("Gaussian O", 0, "27.573642", "4.28e-5", 12, 12),
              ("Gaussian O", 1, "30.845319", "1.38e-4", 13, 12),
              ("Gaussian O", 2, "35.886306", "5.89e-4", 14, 12),
              ("Gaussian X", 0, "10.136876", "1.35e-2", 16, 16),
              ("Gaussian X", 1, "15.026035", "3.56e-3", 17, 16),
              ("Gaussian X", 2, "17.970110", "8.76e-3", 14, 12)]
    for case, k, vqe_str, err_str, Lk, L0 in table1:
        ref = exact_ref[(case, k)]
        vqe = float(vqe_str)
        got = 100.0 * abs(vqe - ref) / ref
        # rounding of the printed VQE value propagates straight into the error
        prop = 100.0 * last_place_tol(vqe_str) / ref
        # the claimed error and the printed VQE value round independently,
        # so their allowances add
        chk(P, f"{case} k={k}: frequency error vs converged reference",
            "Table 1 / Eq.(20)", err_str, got, "%",
            tol=last_place_tol(err_str) + prop)
        chk(P, f"{case} k={k}: Lk equals L0+k as Sec 3.1 states",
            "Sec 3.1 / Table 1", f"{float(Lk):.1f}", float(L0 + k), "layers")

    for i, (vqe_str, err) in enumerate([("23.408624", "1.2e-3"),
                                        ("28.069008", "9.0e-5"),
                                        ("33.536952", "1.9e-3")]):
        ref = f_g45[i]
        got = 100.0 * abs(float(vqe_str) - ref) / ref
        chk(P, f"Fig 3 O-scan k={i}: frequency error vs converged reference",
            "Sec 4.2", err, got, "%",
            tol=last_place_tol(err) + 100.0 * last_place_tol(vqe_str) / ref)
    for i, (vqe_str, err, N0, k) in enumerate(
            [("12.536540", "1.5e-3", 1.35e18, 0),
             ("19.234257", "0.11e-3", 3.60e18, 1),
             ("20.647973", "2.6e-3", 4.05e18, 2)]):
        _, w, _ = xsolve(N0, k)
        ref = w / (2 * np.pi) / 1e9
        got = 100.0 * abs(float(vqe_str) - ref) / ref
        chk(P, f"Fig 5 X-scan k={i}: frequency error vs converged reference",
            "Sec 4.3", err, got, "%",
            tol=last_place_tol(err) + 100.0 * last_place_tol(vqe_str) / ref)

    # ============================================================== PART D
    P = "D  Table 1 against the recorded archives"
    o_rows = load_exact_runs(SWEEP / "O_density_sweep_high_density_paper_exact_runs.txt")
    x_rows = load_exact_runs(SWEEP / "X_density_sweep_high_density_paper_exact_runs.txt")
    xacc = load_x_accepted()

    def pick(rows, mode, density):
        for r in rows:
            if r["mode"] == mode and abs(r["density"] - density) < 1e-3 * max(density, 1):
                return r
        raise KeyError((mode, density))

    for k, (fs, es, rs, sd) in enumerate([("17.926444", "6.13e-7", "0.057", 22000),
                                          ("24.822487", "2.75e-7", "0.030", 22001),
                                          ("30.871285", "1.94e-8", "0.005", 22002)]):
        r = pick(o_rows, k, 0.0)
        chk(P, f"Vacuum TM k={k} VQE frequency vs archive", "Table 1", fs,
            r["f_GHz"], "GHz")
        chk(P, f"Vacuum TM k={k} frequency error vs archive", "Table 1", es,
            r["err_pct"], "%")
        chk(P, f"Vacuum TM k={k} field residual vs archive", "Table 1", rs,
            r["resid_pct"], "%")
        chk(P, f"Vacuum TM k={k} seed vs archive", "Table 1", str(float(sd)),
            float(r["seed"]), "", tol=0.5)

    for k, (fs, es, rs, sd) in enumerate([("27.573642", "4.28e-5", "0.342", 524000),
                                          ("30.845319", "1.38e-4", "0.426", 524001),
                                          ("35.886306", "5.89e-4", "0.933", 910001)]):
        r = pick(o_rows, k, 9e18)
        chk(P, f"Gaussian O k={k} VQE frequency vs archive", "Table 1", fs,
            r["f_GHz"], "GHz")
        chk(P, f"Gaussian O k={k} frequency error vs archive", "Table 1", es,
            r["err_pct"], "%")
        chk(P, f"Gaussian O k={k} field residual vs archive", "Table 1", rs,
            r["resid_pct"], "%")
        chk(P, f"Gaussian O k={k} seed vs archive", "Table 1", str(float(sd)),
            float(r["seed"]), "", tol=0.5)

    for k, (fs, refs, es, rs, Lk, sd) in enumerate(
            [("10.136876", "10.135510", "1.35e-2", "0.750", 16, 70164),
             ("15.026035", "15.025500", "3.56e-3", "0.496", 17, 71165),
             ("17.970110", "17.971685", "8.76e-3", "0.320", 14, 72120)]):
        j = xacc[k]
        chk(P, f"Gaussian X k={k} VQE frequency vs archive", "Table 1", fs,
            j["f_GHz"], "GHz")
        chk(P, f"Gaussian X k={k} reference frequency vs archive", "Table 1",
            refs, j["f_reference_GHz"], "GHz")
        chk(P, f"Gaussian X k={k} frequency error vs archive", "Table 1", es,
            j["frequency_error_pct"], "%")
        chk(P, f"Gaussian X k={k} field residual vs archive", "Table 1", rs,
            j["field_residual_pct"], "%")
        chk(P, f"Gaussian X k={k} layers vs archive", "Table 1", f"{float(Lk):.1f}",
            float(j["effective_layers"]), "layers", tol=0.5)
        chk(P, f"Gaussian X k={k} seed vs archive", "Table 1", str(float(sd)),
            float(j["seed"]), "", tol=0.5)

    for i, (vs, es, rs) in enumerate([("23.408624", "1.2e-3", "1.90"),
                                      ("28.069008", "9.0e-5", "0.46"),
                                      ("33.536952", "1.9e-3", "1.32")]):
        r = pick(o_rows, i, 4.5e18)
        chk(P, f"Fig 3 O-scan k={i} VQE frequency vs archive", "Sec 4.2", vs,
            r["f_GHz"], "GHz")
        chk(P, f"Fig 3 O-scan k={i} field residual vs archive", "Sec 4.2", rs,
            r["resid_pct"], "%")
    for i, (vs, rs, N0) in enumerate([("12.536540", "0.013", 1.35e18),
                                      ("19.234257", "0.006", 3.60e18),
                                      ("20.647973", "0.008", 4.05e18)]):
        r = pick(x_rows, i, N0)
        chk(P, f"Fig 5 X-scan k={i} VQE frequency vs archive", "Sec 4.3", vs,
            r["f_GHz"], "GHz")
        chk(P, f"Fig 5 X-scan k={i} field residual vs archive", "Sec 4.3", rs,
            r["resid_pct"], "%")

    # ============================================================== PART E
    P = "E  method claims the archives can test"
    xacc = load_x_accepted()
    chk(P, "abstract: max O+X frequency error below 0.014%", "Abstract", None,
        max([j["frequency_error_pct"] for j in xacc]
            + [pick(o_rows, k, 9e18)["err_pct"] for k in (0, 1, 2)]), "%")
    chk(P, "abstract: max Gaussian O field residual below 0.94%", "Abstract",
        None, max(pick(o_rows, k, 9e18)["resid_pct"] for k in (0, 1, 2)), "%")
    chk(P, "abstract: max X field residual below 0.75%", "Abstract", None,
        max(j["field_residual_pct"] for j in xacc), "%")
    chk(P, "abstract: max residual across BOTH scans, below 1.9%", "Abstract",
        None, max([pick(o_rows, k, 4.5e18)["resid_pct"] for k in (0, 1, 2)]
                  + [r["resid_pct"] for r in x_rows if r["density"] > 1e17]), "%")
    chk(P, "Sec 4.3: min absolute state overlap, claimed above 0.999999",
        "Sec 4.3", None, min(j["state_overlap"] for j in xacc), "")
    chk(P, "Sec 4.3: max squared gauge overlap, claimed below 1e-10", "Sec 4.3",
        None, max(j["gauge_overlap"] for j in xacc), "")
    chk(P, "Sec 3.3: number of X modes meeting the 0.4% working target",
        "Sec 3.3", "3.0", float(sum(bool(j["met_target"]) for j in xacc)),
        "of 3", tol=0.5)
    chk(P, "Sec 3.1 depth list vs archived Fig 3 O-scan base depth",
        "Sec 3.1", "12.0", float(pick(o_rows, 0, 4.5e18)["layers"]), "layers",
        tol=0.5)
    chk(P, "Sec 3.1 depth list vs archived Fig 5 X-scan base depth",
        "Sec 3.1", "16.0",
        float(pick(x_rows, 0, 1.35e18)["layers"]), "layers", tol=0.5)
    half_bracket_pct = 100.0 * 0.5 * 5e-4
    chk(P, "Sec 3.3 bisection half-bracket resolution on the X frequency",
        "Sec 3.3", None, half_bracket_pct, "%")
    chk(P, "max X frequency error as a fraction of that resolution",
        "Sec 3.3 / Table 1", None,
        max(j["frequency_error_pct"] for j in xacc) / half_bracket_pct, "x")

    # ============================================================== PART F
    # Present only once paper/tighten_xmode_bisection.py has run. These are
    # the replacement numbers, so they are checked against the requirements a
    # reported state must meet, not against the paper's current claims.
    tight = load_tightened()
    if tight is not None:
        meta, trecs = tight
        P = "F  tightened bisection (supersedes Table 1 X rows)"
        half = 100 * 0.5 * meta["config"]["outer_tol"]
        chk(P, "outer bisection half-bracket resolution", "new run", None,
            half, "%")
        for r in trecs:
            k = r["k"]
            chk(P, f"k={k} converged reference frequency", "new run", None,
                r["f_reference_GHz"], "GHz")
            chk(P, f"k={k} VQE frequency", "new run", None, r["f_GHz"], "GHz")
            chk(P, f"k={k} frequency error", "new run", None,
                r["frequency_error_pct"], "%")
            chk(P, f"k={k} frequency error as a multiple of the resolution",
                "must exceed 1 to be resolved", None,
                r["frequency_error_pct"] / half, "x")
            chk(P, f"k={k} field residual within the 1% acceptance gate",
                "Sec 3.3 gate", "0.0",
                max(0.0, r["field_residual_pct"] - 1.0), "% over", tol=1e-12)
            chk(P, f"k={k} residual, tightened minus archived", "new run",
                None, r["field_residual_pct"] - r["archived_residual_pct"],
                "pp")
            chk(P, f"k={k} bisection steps", "new run", None,
                float(r["bisection_steps"]), "")
        chk(P, "largest frequency error, all three modes", "new run", None,
            max(r["frequency_error_pct"] for r in trecs), "%")
        chk(P, "largest field residual, all three modes", "new run", None,
            max(r["field_residual_pct"] for r in trecs), "%")

    if verbose:
        report()
    return list(CLAIMS)


def report(claims=None):
    claims = claims if claims is not None else CLAIMS
    part = None
    for c in claims:
        if c.part != part:
            part = c.part
            print("\n" + "=" * 102)
            print("PART " + part)
            print("=" * 102)
        if c.status == "INFO":
            print(f"  ..  {c.label:<60s} = {c.got:<14.6g} {c.unit}   [{c.where}]")
        elif c.status == "PASS":
            print(f"  ok  {c.label:<60s} = {c.got:<14.9g} {c.unit}")
        else:
            print(f"**FAIL {c.label:<58s} paper {c.claimed_str:<11s} "
                  f"recomputed {c.got:<14.9g} {c.unit} "
                  f"({c.deviation:.0f}x last printed place)  [{c.where}]")
    n_f = sum(1 for c in claims if c.status == "FAIL")
    n_p = sum(1 for c in claims if c.status == "PASS")
    n_i = sum(1 for c in claims if c.status == "INFO")
    print("\n" + "-" * 102)
    print(f"{n_p} verified, {n_f} FAILED, {n_i} informational")
    return n_f


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    run_all()
