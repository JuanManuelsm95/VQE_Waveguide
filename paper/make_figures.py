#!/usr/bin/env python
"""
make_figures.py -- generate every figure used by paper/preliminary.tex.

Run from the repository root with the project's virtualenv:

    ./.venv/bin/python paper/make_figures.py cheap     # no VQE, seconds
    ./.venv/bin/python paper/make_figures.py xmode     # X-mode VQE, ~2 min
    ./.venv/bin/python paper/make_figures.py vqe       # O-mode VQE sweeps, slow
    ./.venv/bin/python paper/make_figures.py all

Expensive results are cached as JSON under paper/figdata/, so re-running only
redraws unless --force is given.  Figures are written to paper/figures/ as PDF.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

FIGDIR = os.path.join(REPO, "paper", "figures")
DATDIR = os.path.join(REPO, "paper", "figdata")
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(DATDIR, exist_ok=True)

from src.coldplasma_vqe_waveguide import WaveguideModeVQA            # noqa: E402
from src.xmode_tensor_vqe_waveguide import XModeTensorVQA            # noqa: E402

# ---------------------------------------------------------------------------
# Shared style and configuration
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 140,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C_VAC, C_PLASMA, C_THEORY = "#1f4e79", "#c0392b", "#7f8c8d"
C_MODE = ["#1f4e79", "#c0392b", "#1e8449"]

LX, LY = 0.015, 0.010          # waveguide cross-section [m]

# O-mode reference configuration (used by every O-mode figure)
OMODE = dict(nx=4, ny=3, n_layers=4, mode_type="TM", Lx=LX, Ly=LY)
# Gaussian profile of notebook 02
N0_GAUSS = 9.0e18
SIG_X, SIG_Y = LX / 4, LY / 4

# X-mode reference configuration (notebook 13)
XMODE = dict(nx=3, ny=3, Lx=LX, Ly=LY, B0=0.1, n_layers=4)
N0_XMODE = 1.0e17
# The draft parameters that fall inside the stop band
N0_STOP, B0_STOP = 9.0e18, 1.0


def gaussian_ne(N0, sx=SIG_X, sy=SIG_Y, Lx=LX, Ly=LY):
    return lambda x, y: N0 * np.exp(-((x - Lx / 2) ** 2) / (2 * sx ** 2)
                                    - ((y - Ly / 2) ** 2) / (2 * sy ** 2))


def save(fig, name):
    path = os.path.join(FIGDIR, name + ".pdf")
    fig.savefig(path)
    fig.savefig(os.path.join(FIGDIR, name + ".png"), dpi=170)   # for review
    plt.close(fig)
    print(f"  wrote {os.path.relpath(path, REPO)}")


def cache(name, builder, force=False):
    """Persist an expensive computation to paper/figdata/<name>.json."""
    path = os.path.join(DATDIR, name + ".json")
    if os.path.exists(path) and not force:
        print(f"  [cache] {name}")
        return json.load(open(path))
    t0 = time.time()
    data = builder()
    json.dump(data, open(path, "w"), indent=1)
    print(f"  [computed] {name} in {time.time() - t0:.0f} s")
    return data


def physical_eigs(M, threshold=1.0):
    e = np.sort(np.linalg.eigvalsh(M))
    return e[e > threshold]


# ===========================================================================
# 1. Geometry and encoding schematic
# ===========================================================================

def fig_geometry():
    fig = plt.figure(figsize=(7.4, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.28)

    # -- (a) cross-section and grid ------------------------------------------
    ax = fig.add_subplot(gs[0])
    nx, ny = 4, 3
    Nx, Ny = 2 ** nx, 2 ** ny
    ax.add_patch(Rectangle((0, 0), LX * 1e3, LY * 1e3, facecolor="#eaf2f8",
                           edgecolor="k", lw=2.2, zorder=0))
    for i in range(1, Nx):
        ax.plot([i * LX * 1e3 / Nx] * 2, [0, LY * 1e3], color="k", lw=0.35,
                alpha=0.35, zorder=1)
    for j in range(1, Ny):
        ax.plot([0, LX * 1e3], [j * LY * 1e3 / Ny] * 2, color="k", lw=0.35,
                alpha=0.35, zorder=1)
    xs = (np.arange(Nx) + 0.5) * LX * 1e3 / Nx
    ys = (np.arange(Ny) + 0.5) * LY * 1e3 / Ny
    XX, YY = np.meshgrid(xs, ys)
    ax.plot(XX, YY, ".", color=C_VAC, ms=2.6)
    ax.set_xlim(-0.5, LX * 1e3 + 0.5)
    ax.set_ylim(-2.1, LY * 1e3 + 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ [mm]")
    ax.set_ylabel(r"$y$ [mm]")
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_title(r"(a) cross-section, $2^{n_x}\!\times\!2^{n_y}$ cell centres")
    ax.grid(False)
    ax.annotate("", xy=(0, -0.7), xytext=(LX * 1e3 / Nx, -0.7),
                arrowprops=dict(arrowstyle="<->", lw=0.9, color=C_VAC))
    ax.text(LX * 1e3 / Nx / 2, -1.55, r"$\Delta x = L_x/2^{n_x}$",
            fontsize=7.5, color=C_VAC, ha="left")
    ax.text(LX * 1e3 / 2, LY * 1e3 + 0.25, "PEC wall", ha="center",
            fontsize=7.5)

    # -- (b) qubit register --------------------------------------------------
    ax = fig.add_subplot(gs[1])
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.text(5, 9.3, r"amplitude encoding: $N_xN_y = 2^{n_x+n_y}$ amplitudes",
            ha="center", fontsize=8.5)
    ax.text(5, 8.3, r"$|\psi\rangle=\sum_{j,i}\Psi_{ji}\,"
                    r"|j\rangle_y|i\rangle_x$", ha="center", fontsize=10)
    for q in range(7):
        y = 6.9 - q * 0.85
        col = C_VAC if q < 4 else C_PLASMA
        ax.plot([1.2, 8.8], [y, y], color=col, lw=1.4)
        ax.text(0.85, y, rf"$q_{q}$", ha="right", va="center", fontsize=8)
    ax.annotate("", xy=(9.35, 6.95), xytext=(9.35, 4.4),
                arrowprops=dict(arrowstyle="-", lw=1.4, color=C_VAC))
    ax.text(9.6, 5.7, r"$x$-register" "\n" r"($n_x=4$)", va="center",
            fontsize=7.5, color=C_VAC)
    ax.annotate("", xy=(9.35, 3.55), xytext=(9.35, 1.85),
                arrowprops=dict(arrowstyle="-", lw=1.4, color=C_PLASMA))
    ax.text(9.6, 2.7, r"$y$-register" "\n" r"($n_y=3$)", va="center",
            fontsize=7.5, color=C_PLASMA)
    ax.text(5, 0.7, r"$128$ grid points $\;\rightarrow\;7$ qubits",
            ha="center", fontsize=8.5, style="italic")
    ax.set_title("(b) qubit encoding")

    save(fig, "fig_geometry")


# ===========================================================================
# 2. Density profile and induced potential
# ===========================================================================

def fig_profile():
    s = WaveguideModeVQA(**OMODE, Ne_func=gaussian_ne(N0_GAUSS))
    Nx, Ny = 2 ** s.nx, 2 ** s.ny
    Vp = s.plasma_potential_flat.reshape(Ny, Nx)
    Ne = Vp * (s.c ** 2 * s.me * s.eps0 / s.qe ** 2)

    vac = WaveguideModeVQA(**OMODE)
    lam0 = physical_eigs(vac.M_dense)[0]

    ext = [0, LX * 1e3, 0, LY * 1e3]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.75))

    im = axes[0].imshow(Ne, origin="lower", extent=ext, aspect="auto",
                        cmap="magma")
    fig.colorbar(im, ax=axes[0], label=r"$N_e$ [m$^{-3}$]")
    axes[0].set_title(r"(a) electron density $N_e(x,y)$")

    im = axes[1].imshow(Vp, origin="lower", extent=ext, aspect="auto",
                        cmap="viridis")
    fig.colorbar(im, ax=axes[1], label=r"$V_p=\omega_p^2/c^2$ [m$^{-2}$]")
    cs = axes[1].contour(np.linspace(0, LX * 1e3, Nx),
                         np.linspace(0, LY * 1e3, Ny), Vp,
                         levels=[lam0], colors="w", linewidths=1.6)
    axes[1].clabel(cs, fmt={lam0: r"$V_p=\lambda_0^{\rm vac}$"}, fontsize=7)
    axes[1].set_title(r"(b) O-mode potential, cutoff contour")

    for ax in axes:
        ax.set_xlabel(r"$x$ [mm]")
        ax.grid(False)
    axes[0].set_ylabel(r"$y$ [mm]")

    save(fig, "fig_profile")


# ===========================================================================
# 3. Stix diagram
# ===========================================================================

def fig_stix():
    s = XModeTensorVQA(**XMODE, Ne_func=gaussian_ne(N0_XMODE))
    wc, wp = s.omega_c, np.sqrt(s.wp2_max)
    wR = s.r_cutoff()
    ghz = 2 * np.pi * 1e9

    f = np.linspace(0.15, 9.0, 4000)          # GHz
    w = f * ghz
    den = w ** 2 - wc ** 2
    S = 1.0 - wp ** 2 / den
    D = (wc / w) * wp ** 2 / den
    R, L = S + D, S - D

    def mask(y, guard):
        """Blank out the neighbourhood of a pole so no line is drawn across it."""
        out = np.array(y, dtype=float)
        out[guard] = np.nan
        return out

    pole_res = np.abs(den) < 4e-2 * wc ** 2          # cyclotron resonance
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharex=True)

    ax = axes[0]
    for y, lab, c, ls in ((S, r"$S$", C_VAC, "-"), (D, r"$D$", C_PLASMA, "-"),
                          (R, r"$R$", "#1e8449", "--"),
                          (L, r"$L$", "#8e44ad", "--")):
        ax.plot(f, mask(y, pole_res), ls, color=c, lw=1.3, label=lab)
    ax.set_ylim(-6, 6)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Stix parameter")
    ax.set_title("(a) Stix parameters")
    ax.legend(ncol=4, loc="lower right", frameon=False, columnspacing=1.1,
              handlelength=1.6)

    ax = axes[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        invR = mask(1.0 / R, pole_res | (np.abs(R) < 0.06))
        invL = mask(1.0 / L, pole_res | (np.abs(L) < 0.06))
    ax.plot(f, invR, "-", color="#1e8449", lw=1.4, label=r"$1/R$")
    ax.plot(f, invL, "-", color="#8e44ad", lw=1.4, label=r"$1/L$")
    ax.axhline(1.0, color=C_THEORY, lw=1.0, ls=":")
    ax.text(8.85, 1.18, r"$1$", color=C_THEORY, fontsize=8, ha="right")
    ax.set_ylim(-2.5, 4)
    ax.set_ylabel(r"eigenvalues of $A$")
    ax.set_title(r"(b) spectrum of $A=\mathrm{rot}(\varepsilon_\perp^{-1})$")
    ax.legend(loc="lower right", frameon=False, handlelength=1.6)
    ax.annotate(r"$A\succ 1$ here", xy=(6.2, 1.28), xytext=(6.0, 2.9),
                fontsize=7.5, color="0.3", ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.8, color="0.45"))

    for ax in axes:
        lo, hi = ax.get_ylim()
        ax.axvspan(0, wR / ghz, color=C_PLASMA, alpha=0.07, zorder=0)
        for j, (val, lab, c) in enumerate(
                ((wc / ghz, r"$\omega_c$", "#7d3c98"),
                 (wp / ghz, r"$\omega_{p,\max}$", "#b9770e"),
                 (wR / ghz, r"$\omega_R$", C_PLASMA))):
            ax.axvline(val, color=c, lw=0.9, ls="-.", alpha=0.85)
            y = hi - (0.06 + 0.085 * (j % 2)) * (hi - lo)
            ax.text(val, y, lab, color=c, fontsize=7.5, ha="center",
                    va="center",
                    bbox=dict(fc="w", ec="none", alpha=0.85, pad=0.5))
        ax.set_xlabel(r"$\omega/2\pi$ [GHz]")
        ax.set_xlim(0.15, 9.0)
        ax.set_ylim(lo, hi)
    axes[0].text(1.15, -4.3, "stop band", color=C_PLASMA, fontsize=7.5,
                 ha="center", style="italic", rotation=90)

    save(fig, "fig_stix")


# ===========================================================================
# 4. X-mode self-consistency and the stop band
# ===========================================================================

def fig_selfconsistency():
    ghz = 2 * np.pi * 1e9

    def curves(solver, fmin, fmax, n=90, kmax=3):
        f = np.linspace(fmin, fmax, n)
        out = np.full((kmax, n), np.nan)
        for a, ff in enumerate(f):
            lam, _ = solver._classical_spectrum(ff * ghz)
            for k in range(min(kmax, len(lam))):
                out[k, a] = solver.c * np.sqrt(lam[k]) / ghz
        return f, out

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))

    # (a) propagating case
    s = XModeTensorVQA(**XMODE, Ne_func=gaussian_ne(N0_XMODE))
    wR = s.r_cutoff() / ghz
    f, cur = curves(s, wR * 1.001, 22.0)
    ax = axes[0]
    ax.plot(f, f, color="k", lw=1.0, ls="--", label=r"$\omega\mapsto\omega$")
    for k in range(3):
        ax.plot(f, cur[k], color=C_MODE[k], lw=1.4, label=rf"$k={k}$")
    for k in range(3):
        w, _, _ = s.solve_xmode(k, verbose=False)
        ax.plot(w / ghz, w / ghz, "o", color=C_MODE[k], ms=5.5, mec="k",
                mew=0.6, zorder=5)
    ax.axvspan(0, wR, color=C_PLASMA, alpha=0.08, zorder=0)
    ax.axvline(wR, color=C_PLASMA, lw=0.9, ls="-.")
    ax.text(wR, 4.2, r"$\omega_R$", color=C_PLASMA, fontsize=8, ha="center",
            bbox=dict(fc="w", ec="none", alpha=0.85, pad=0.6))
    ax.set_xlim(3.0, 22.0)
    ax.set_ylim(3.0, 22.0)
    ax.set_title(r"(a) $N_0=10^{17}$ m$^{-3}$, $B_0=0.1$ T"
                 "\n(three self-consistent modes)")
    ax.legend(loc="lower right", frameon=False, ncol=2, columnspacing=1.0)

    # (b) stop-band case
    s2 = XModeTensorVQA(nx=XMODE["nx"], ny=XMODE["ny"], Lx=LX, Ly=LY,
                        B0=B0_STOP, n_layers=XMODE["n_layers"],
                        Ne_func=gaussian_ne(N0_STOP))
    wR2 = s2.r_cutoff() / ghz
    f2, cur2 = curves(s2, wR2 * 1.001, 90.0)
    ax = axes[1]
    ax.plot(f2, f2, color="k", lw=1.0, ls="--", label=r"$\omega\mapsto\omega$")
    for k in range(3):
        ax.plot(f2, cur2[k], color=C_MODE[k], lw=1.4, label=rf"$k={k}$")
    ax.axvspan(0, wR2, color=C_PLASMA, alpha=0.08, zorder=0)
    ax.axvline(wR2, color=C_PLASMA, lw=0.9, ls="-.")
    ax.text(wR2, 3.0, r"$\omega_R$", color=C_PLASMA, fontsize=8, ha="center",
            bbox=dict(fc="w", ec="none", alpha=0.85, pad=0.6))
    ax.annotate("", xy=(58, 58), xytext=(58, 18),
                arrowprops=dict(arrowstyle="<->", lw=1.0, color="0.35"))
    ax.text(60, 38, "no crossing:\ncurves stay\nbelow the\ndiagonal",
            fontsize=7.5, va="center", color="0.3")
    ax.set_xlim(0.0, 90.0)
    ax.set_ylim(0.0, 90.0)
    ax.set_title(r"(b) $N_0=9\times10^{18}$ m$^{-3}$, $B_0=1$ T"
                 "\n(stop band: no solution)")
    ax.legend(loc="upper left", frameon=False, ncol=2, columnspacing=1.0)

    for ax in axes:
        ax.set_xlabel(r"$\omega/2\pi$ [GHz]")
        ax.set_ylabel(r"$c\sqrt{\lambda_k(\omega)}\,/\,2\pi$ [GHz]")
        ax.set_aspect("equal")

    save(fig, "fig_selfconsistency")


# ===========================================================================
# 5. Bisection convergence
# ===========================================================================

def fig_bisection():
    ghz = 2 * np.pi * 1e9
    s = XModeTensorVQA(**XMODE, Ne_func=gaussian_ne(N0_XMODE))

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    nmax = 0
    for k in range(3):
        w, _, hist = s.solve_xmode(k, verbose=False)
        h = np.array(hist[2:])              # drop the bracket endpoints
        nmax = max(nmax, len(h))
        axes[0].semilogy(np.arange(len(h)), np.abs(h - w) / w, "o-", ms=3,
                         lw=1.1, color=C_MODE[k], label=rf"$k={k}$")
        g = np.abs(np.array([s.c * np.sqrt(s._classical_spectrum(x)[0][k]) - x
                             for x in h]))
        axes[1].semilogy(np.arange(len(h)), g, "o-", ms=3, lw=1.1,
                         color=C_MODE[k], label=rf"$k={k}$")

    i = np.arange(nmax)
    axes[0].semilogy(i, 2e-2 * 2.0 ** (-i.astype(float)), "--", color="0.45",
                     lw=1.0, label=r"$\propto 2^{-i}$")
    axes[0].set_ylabel(r"$|\omega_i-\omega^\star|/\omega^\star$")
    axes[0].set_title("(a) geometric convergence of the bracket")
    axes[1].set_ylabel(r"$|g(\omega_i)|$  [rad s$^{-1}$]")
    axes[1].set_title(r"(b) residual $|c\sqrt{\lambda_k(\omega)}-\omega|$")
    for ax in axes:
        ax.set_xlabel("bisection iteration $i$")
        ax.legend(frameon=False, ncol=2, columnspacing=1.0)

    save(fig, "fig_bisection")


# ===========================================================================
# 6. X-mode fields (VQE)
# ===========================================================================

def fig_xfields(force=False):
    ghz = 2 * np.pi * 1e9
    s = XModeTensorVQA(**XMODE, Ne_func=gaussian_ne(N0_XMODE))

    def build():
        out = {"modes": []}
        for k in range(3):
            w_cl, psi_cl, _ = s.solve_xmode(k, verbose=False)
            w_vq, psi, _, _ = s.solve_xmode_vqe(k, verbose=False)
            ov = abs(np.vdot(psi_cl / np.linalg.norm(psi_cl),
                             psi / np.linalg.norm(psi)))
            out["modes"].append(dict(
                k=k,
                f_classical=w_cl / ghz, f_vqe=w_vq / ghz,
                f_vacuum=s.vacuum_cutoff_seed(k) / ghz,
                overlap=float(ov),
                psi_re=np.real(psi).tolist(), psi_im=np.imag(psi).tolist()))
        return out

    data = cache("xmode_vqe", build, force)

    Nx, Ny = 2 ** s.nx, 2 ** s.ny
    ext = [0, LX * 1e3, 0, LY * 1e3]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.0))
    for k, m in enumerate(data["modes"]):
        psi = (np.array(m["psi_re"]) + 1j * np.array(m["psi_im"])).reshape(Ny, Nx)
        im = axes[0, k].imshow(np.abs(psi), origin="lower", extent=ext,
                               aspect="auto", cmap="inferno")
        fig.colorbar(im, ax=axes[0, k])
        v = np.abs(np.real(psi)).max()
        im = axes[1, k].imshow(np.real(psi), origin="lower", extent=ext,
                               aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
        fig.colorbar(im, ax=axes[1, k])
        axes[0, k].set_title(rf"$k={k}$,  $f={m['f_vqe']:.3f}$ GHz"
                             "\n" rf"(vacuum {m['f_vacuum']:.3f} GHz)",
                             fontsize=8)
    axes[0, 0].set_ylabel(r"$|\psi|$" "\n" r"$y$ [mm]")
    axes[1, 0].set_ylabel(r"$\mathrm{Re}\,\psi$" "\n" r"$y$ [mm]")
    for ax in axes.ravel():
        ax.grid(False)
    for ax in axes[1]:
        ax.set_xlabel(r"$x$ [mm]")
    for ax in axes[0]:
        ax.set_xticklabels([])

    save(fig, "fig_xfields")

    # console summary the paper table is built from
    print("  X-mode summary (k, vacuum, classical, VQE, rel.err %, overlap):")
    for m in data["modes"]:
        rel = abs(m["f_vqe"] - m["f_classical"]) / m["f_classical"] * 100
        print(f"    {m['k']}  {m['f_vacuum']:.6f}  {m['f_classical']:.6f}  "
              f"{m['f_vqe']:.6f}  {rel:.4f}  {m.get('overlap', float('nan')):.5f}")


# ===========================================================================
# 7. O-mode: dispersion sweep, fields, convergence  (the slow block)
# ===========================================================================

SWEEP_NE = [0.0, 1e15, 1e16, 1e17, 5e17, 1e18]
N_RESTARTS = 4          # multi-start; the remedy the paper argues for
BETA = 4e5


def _fast_cost_factory(solver, k, prev_states):
    """Exactly the solver's cost, evaluated from the NumPy statevector.

    Identical numbers to ``WaveguideModeVQA.cost_function`` (asserted below);
    the 8-term Pauli decomposition exists to bound *hardware* measurement cost,
    and under noiseless simulation the two paths agree to machine precision.
    This is the same fast-oracle argument used by
    ``scripts/eval_ansatz_topology.py``.
    """
    from src.pinn_warmstart_vqe import ansatz_statevector
    M = solver.M_dense
    n, L = solver.n, solver._effective_layers(k)

    def cost(p):
        psi = np.real(ansatz_statevector(p, n, L, solver.ansatz_type))
        c = float(psi @ (M @ psi))
        for phi in prev_states:
            c += BETA * abs(np.vdot(phi, psi)) ** 2
        return c

    return cost, (lambda p: np.real(ansatz_statevector(p, n, L,
                                                       solver.ansatz_type)))


def _verify_fast_oracle():
    """Fail loudly if the fast path ever stops matching the production one."""
    from qiskit.quantum_info import Statevector
    rng = np.random.default_rng(7)
    for cfg in (dict(**OMODE), dict(**OMODE, plasma_density=1e18)):
        s = WaveguideModeVQA(**cfg)
        p = rng.uniform(-np.pi, np.pi, s.n * s.n_layers)
        cost, _ = _fast_cost_factory(s, 0, [])
        ref = s.cost_function(p, 0, BETA)
        dev = abs(cost(p) - ref) / abs(ref)
        assert dev < 1e-10, f"fast oracle deviates by {dev:.3e}"
    print(f"  fast oracle verified against cost_function (rel. dev < 1e-10)")


def _solve_multistart(solver, k, prev_states, maxiter=400):
    """L-BFGS-B from N_RESTARTS random starts; keep the best."""
    from scipy.optimize import minimize
    cost, statevec = _fast_cost_factory(solver, k, prev_states)
    n_params = solver.n * solver._effective_layers(k)
    best = None
    for seed in range(N_RESTARTS):
        rng = np.random.default_rng(1000 * k + seed)
        x0 = rng.uniform(-np.pi, np.pi, n_params)
        hist = []
        res = minimize(cost, x0, method="L-BFGS-B",
                       callback=lambda xk: hist.append(cost(xk)),
                       options={"maxiter": maxiter})
        if res.fun < 1.0:                     # non-physical TE null mode
            continue
        if best is None or res.fun < best[0]:
            best = (float(res.fun), res.x, hist)
    if best is None:
        raise RuntimeError(f"all restarts unphysical for k={k}")
    fun, x, hist = best
    psi = statevec(x)
    bare = float(psi @ (solver.M_dense @ psi))   # penalty-free eigenvalue
    return bare, x, hist, psi


def _omode_runs(force=False):
    def build():
        _verify_fast_oracle()
        out = {"sweep": [], "vacuum": [], "plasma": [], "n_restarts": N_RESTARTS}
        vac = WaveguideModeVQA(**OMODE)
        out["lam_vac_classical"] = float(physical_eigs(vac.M_dense)[0])

        # (a) density sweep, ground mode only
        for ne in SWEEP_NE:
            s = WaveguideModeVQA(**OMODE, plasma_density=ne)
            lam, _, _, _ = _solve_multistart(s, 0, [])
            exact = float(physical_eigs(s.M_dense)[0])
            out["sweep"].append(dict(
                ne=ne, lam_vqe=lam, lam_exact=exact,
                f_vqe=float(s.compute_cutoff_frequency(lam))))
            print(f"  sweep Ne={ne:8.1e}  lambda={lam:12.3f}  "
                  f"exact={exact:12.3f}  ({abs(lam-exact)/exact*100:.2e} %)")

        # (b) modes k=0,1,2, vacuum and Gaussian plasma: fields + traces
        for tag, kwargs in (("vacuum", {}),
                            ("plasma", dict(Ne_func=gaussian_ne(N0_GAUSS)))):
            s = WaveguideModeVQA(**OMODE, **kwargs)
            exact = physical_eigs(s.M_dense)
            prev = []
            for k in range(3):
                lam, x, hist, psi = _solve_multistart(s, k, prev)
                prev.append(psi)
                Nx, Ny = 2 ** s.nx, 2 ** s.ny
                out[tag].append(dict(
                    k=k, lam_vqe=lam, lam_exact=float(exact[k]),
                    history=[float(v) for v in hist],
                    field=(-psi.reshape(Ny, Nx)).tolist()))
                print(f"  {tag} k={k}  lambda={lam:12.3f}  "
                      f"exact={exact[k]:12.3f}  "
                      f"({abs(lam-exact[k])/exact[k]*100:.2e} %)")
        return out

    return cache("omode_vqe", build, force)


def fig_dispersion(force=False):
    data = _omode_runs(force)
    s = WaveguideModeVQA(**OMODE)
    c, qe, me, eps0 = s.c, s.qe, s.me, s.eps0
    w_c0 = c * np.sqrt(data["lam_vac_classical"])

    ne_t = np.logspace(12, 18.5, 400)
    f_t = np.sqrt(w_c0 ** 2 + (qe ** 2 / (me * eps0)) * ne_t) / (2 * np.pi) / 1e9

    ne = np.array([max(r["ne"], 1e12) for r in data["sweep"]])
    f_v = np.array([r["f_vqe"] for r in data["sweep"]]) / 1e9
    f_ref = np.sqrt(w_c0 ** 2 + (qe ** 2 / (me * eps0))
                    * np.array([r["ne"] for r in data["sweep"]])) / (2 * np.pi) / 1e9

    fig, axes = plt.subplots(2, 1, figsize=(4.9, 4.1), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 1.15],
                                              hspace=0.12))
    axes[0].semilogx(ne_t, f_t, "-", color=C_THEORY, lw=1.6,
                     label=r"$f=\frac{1}{2\pi}\sqrt{\omega_{c0}^2+\omega_p^2}$")
    axes[0].semilogx(ne, f_v, "o", color=C_PLASMA, ms=5.5, mec="k", mew=0.5,
                     label="VQE")
    axes[0].set_ylabel(r"$f=\omega/2\pi$ [GHz]")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_title(rf"O-mode dispersion, uniform fill, "
                      rf"${2**OMODE['nx']}\times{2**OMODE['ny']}$ grid")

    axes[1].semilogx(ne, np.abs(f_v - f_ref) / f_ref * 100, "o-",
                     color=C_PLASMA, ms=4.5, lw=1.0)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("rel. dev.\n[\%]", fontsize=8)
    axes[1].set_xlabel(r"$N_e$ [m$^{-3}$]")

    save(fig, "fig_dispersion")

    print("  dispersion sweep (Ne, lambda_vqe, lambda_exact, f_vqe GHz):")
    for r in data["sweep"]:
        print(f"    {r['ne']:.1e}  {r['lam_vqe']:.2f}  {r['lam_exact']:.2f}  "
              f"{r['f_vqe']/1e9:.4f}")


def fig_fields(force=False):
    data = _omode_runs(force)
    s = WaveguideModeVQA(**OMODE)
    ext = [0, LX * 1e3, 0, LY * 1e3]

    fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.9))
    for row, tag in enumerate(("vacuum", "plasma")):
        for k, m in enumerate(data[tag]):
            F = np.array(m["field"])
            # global sign is arbitrary: fix it so the dominant lobe is positive
            F *= np.sign(F.ravel()[np.argmax(np.abs(F))])
            v = np.abs(F).max()
            im = axes[row, k].imshow(F, origin="lower", extent=ext,
                                     aspect="auto", cmap="RdBu_r",
                                     vmin=-v, vmax=v)
            fig.colorbar(im, ax=axes[row, k])
            f = s.compute_cutoff_frequency(m["lam_vqe"]) / 1e9
            axes[row, k].set_title(rf"$k={k}$,  $f={f:.3f}$ GHz", fontsize=8)
            axes[row, k].grid(False)
    axes[0, 0].set_ylabel("vacuum\n" r"$y$ [mm]")
    axes[1, 0].set_ylabel("Gaussian plasma\n" r"$y$ [mm]")
    for ax in axes[1]:
        ax.set_xlabel(r"$x$ [mm]")
    for ax in axes[0]:
        ax.set_xticklabels([])

    save(fig, "fig_fields")


def fig_convergence(force=False):
    data = _omode_runs(force)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for ax, tag, ttl in ((axes[0], "vacuum", "(a) vacuum"),
                         (axes[1], "plasma", "(b) Gaussian plasma")):
        for m in data[tag]:
            h = np.array(m["history"])
            ax.semilogy(np.arange(1, len(h) + 1), h, lw=1.2,
                        color=C_MODE[m["k"]], label=rf"$k={m['k']}$")
            ax.axhline(m["lam_exact"], color=C_MODE[m["k"]], lw=0.8, ls="--")
        ax.set_xlabel("iteration")
        ax.set_title(ttl)
        ax.legend(frameon=False, ncol=3, columnspacing=1.0)
        ax.set_yticks([2e5, 5e5, 1e6, 2e6, 5e6])
        ax.set_yticklabels([r"$2\times10^5$", r"$5\times10^5$", r"$10^6$",
                            r"$2\times10^6$", r"$5\times10^6$"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_ylim(1.1e5, 6e6)
    axes[0].set_ylabel(r"cost $C_k(\theta)$ [m$^{-2}$]")
    save(fig, "fig_convergence")


# ===========================================================================
# 7b. Grid-refinement convergence of the discrete operator
# ===========================================================================

def fig_refinement():
    """The vacuum operator is separable, so its spectrum follows from the two
    1-D blocks: eigenvalues are sums lambda_x + lambda_y.  That makes a deep
    refinement study essentially free."""
    s0 = WaveguideModeVQA(nx=2, ny=2, n_layers=1, mode_type="TM")

    def blocks(nq_x, nq_y, bc):
        Mx = s0._build_1d_matrix(nq_x, bc, LX / 2 ** nq_x)
        My = s0._build_1d_matrix(nq_y, bc, LY / 2 ** nq_y)
        return (np.sort(np.linalg.eigvalsh(Mx)),
                np.sort(np.linalg.eigvalsh(My)))

    # (mode label, boundary, x-index, y-index, analytic lambda)
    modes = [
        (r"TM$_{11}$", "D", 0, 0, np.pi ** 2 * (1 / LX ** 2 + 1 / LY ** 2)),
        (r"TM$_{21}$", "D", 1, 0, np.pi ** 2 * (4 / LX ** 2 + 1 / LY ** 2)),
        (r"TM$_{22}$", "D", 1, 1, np.pi ** 2 * (4 / LX ** 2 + 4 / LY ** 2)),
        (r"TE$_{10}$", "N", 1, 0, np.pi ** 2 / LX ** 2),
    ]
    cols = [C_VAC, C_PLASMA, "#1e8449", "#7d3c98"]

    # keep the 2:1 qubit-count offset of the reference configuration
    pairs = [(nq, nq - 1) for nq in range(3, 11)]

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for (lab, bc, ix, iy, ref), col in zip(modes, cols):
        h, err = [], []
        for nqx, nqy in pairs:
            ex, ey = blocks(nqx, nqy, bc)
            lam = ex[ix] + ey[iy]
            h.append(LX / 2 ** nqx)
            err.append(abs(lam - ref) / ref * 100)
        ax.loglog(np.array(h) * 1e3, err, "o-", color=col, lw=1.3, ms=4.2,
                  label=lab)
        if lab == r"TM$_{11}$":
            first = err[0]
            h0 = h[0] * 1e3

    hh = np.array([LX / 2 ** nqx for nqx, _ in pairs]) * 1e3
    ax.loglog(hh, first * 3.5 * (hh / h0) ** 2, "--", color="0.45", lw=1.0,
              label=r"$\mathcal{O}(h^2)$")

    hv = LX / 2 ** OMODE["nx"] * 1e3
    ax.axvline(hv, color="0.6", lw=0.9, ls=":")
    ax.annotate("grid used\nby the VQE", xy=(hv, 3e-3),
                xytext=(hv * 0.42, 3e-3), fontsize=7.5, color="0.35",
                va="center", ha="center")

    ax.set_xlabel(r"cell size $\Delta x$ [mm]  ($\Delta y = 2\Delta x/3$)")
    ax.set_ylabel(r"deviation of $\lambda$ from analytic [%]")
    ax.set_title("Convergence of the discrete operator")
    ax.legend(frameon=False, ncol=2, columnspacing=1.0)
    save(fig, "fig_refinement")

    for lab, bc, ix, iy, ref in modes:
        line = []
        for nqx, nqy in pairs[:5]:
            ex, ey = blocks(nqx, nqy, bc)
            line.append(f"{abs(ex[ix]+ey[iy]-ref)/ref*100:.3f}%")
        print(f"  {lab}: " + ", ".join(line))


# ===========================================================================
# 9. Entangler topology sweep (from the stored sweep data)
# ===========================================================================

def fig_topology():
    path = os.path.join(REPO, "data", "ansatz_topology_results.json")
    runs = json.load(open(path))["runs"]
    A = [r for r in runs if r["exp"] == "A"]
    ents = ["HEA", "CIRC", "ALT"]
    cols = {"HEA": C_VAC, "CIRC": C_PLASMA, "ALT": "#1e8449"}
    layers = sorted({r["n_layers"] for r in A})

    FLOOR = 2e-3
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    fig.subplots_adjust(wspace=0.34)
    for e in ents:
        med, q1, q3, nf = [], [], [], []
        for l in layers:
            err = np.array([abs(r["rel_err"]) for r in A
                            if r["entangler"] == e and r["n_layers"] == l])
            nfe = np.array([r["nfev"] for r in A
                            if r["entangler"] == e and r["n_layers"] == l])
            med.append(np.median(err)); q1.append(np.percentile(err, 25))
            q3.append(np.percentile(err, 75)); nf.append(np.median(nfe))
        axes[0].plot(layers, np.maximum(med, FLOOR), "o-", color=cols[e],
                     lw=1.3, ms=4.5, label=e)
        axes[0].fill_between(layers, np.maximum(q1, FLOOR),
                             np.maximum(q3, FLOOR), color=cols[e], alpha=0.12)
        axes[1].plot(layers, nf, "o-", color=cols[e], lw=1.3, ms=4.5, label=e)

    axes[0].set_yscale("log")
    axes[0].set_ylim(FLOOR / 2.2, 8)
    axes[0].axhspan(FLOOR / 2.2, FLOOR, color="0.85", zorder=0)
    axes[0].text(layers[0] + 0.05, FLOOR / 1.5,
                 "converged to machine precision", fontsize=6.8, ha="left",
                 va="center", color="0.35", style="italic")
    axes[0].set_ylabel(r"median $|$rel. error$|$ [%]")
    axes[0].set_title("(a) accuracy vs depth")
    axes[1].set_ylabel("median cost evaluations")
    axes[1].set_title("(b) cost vs depth")
    for ax in axes:
        ax.set_xlabel(r"ansatz layers $l$")
        ax.set_xticks(layers)
        ax.legend(frameon=False, loc="upper right" if ax is axes[0]
                  else "upper left")

    # paired comparison inset
    pair = {}
    for r in A:
        pair.setdefault((r["n_layers"], r["seed"]), {})[r["entangler"]] = \
            abs(r["rel_err"])
    w = sum(1 for v in pair.values() if "HEA" in v and "CIRC" in v
            and v["CIRC"] < v["HEA"] * 0.99)
    lo = sum(1 for v in pair.values() if "HEA" in v and "CIRC" in v
             and v["CIRC"] > v["HEA"] * 1.01)
    tie = sum(1 for v in pair.values() if "HEA" in v and "CIRC" in v) - w - lo
    axes[0].text(0.03, 0.30,
                 f"paired CIRC vs HEA:\n{w} better / {lo} worse / {tie} tie",
                 transform=axes[0].transAxes, ha="left", va="bottom",
                 fontsize=7.2,
                 bbox=dict(fc="w", ec="0.7", lw=0.6, pad=2.5))

    save(fig, "fig_topology")
    print(f"  paired CIRC vs HEA: {w} better, {lo} worse, {tie} tie")


# ===========================================================================

GROUPS = {
    "cheap":      [fig_geometry, fig_profile, fig_stix, fig_selfconsistency,
                   fig_bisection, fig_topology, fig_refinement],
    "xmode":      [fig_xfields],
    "vqe":        [fig_dispersion, fig_fields, fig_convergence],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*", default=["cheap"])
    ap.add_argument("--force", action="store_true",
                    help="recompute cached results")
    args = ap.parse_args()

    groups = list(GROUPS) if "all" in args.groups else args.groups
    for g in groups:
        print(f"\n=== {g} ===")
        for fn in GROUPS[g]:
            print(f"- {fn.__name__}")
            try:
                fn(force=args.force) if "force" in fn.__code__.co_varnames \
                    else fn()
            except Exception as exc:            # keep going, report at the end
                import traceback
                traceback.print_exc()
                print(f"  !! {fn.__name__} FAILED: {exc}")


if __name__ == "__main__":
    main()
