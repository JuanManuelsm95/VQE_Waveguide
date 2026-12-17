"""
Tests for the tensor-formulation X-mode solver (`XModeTensorVQA`).

Ground truth is exact diagonalisation of H(ω), consistent with the repo-wide
convention that `M_dense`-style dense operators are the source of truth.
Grids are kept at the 4-qubit minimum (nx = ny = 2) for speed, except the
stop-band test which needs the 8×8 grid for the low modes to dodge the
density peak.
"""

import numpy as np
import pytest

from src.xmode_tensor_vqe_waveguide import XModeTensorVQA

LX, LY = 0.015, 0.010
REL_TOL = 0.05


def make_gaussian(N0):
    sx, sy = LX / 4, LY / 4
    return lambda x, y: N0 * np.exp(-(x - LX/2)**2 / (2*sx**2)
                                    - (y - LY/2)**2 / (2*sy**2))


@pytest.fixture(scope="module")
def solver():
    return XModeTensorVQA(nx=2, ny=2, Lx=LX, Ly=LY, B0=0.1,
                          Ne_func=make_gaussian(1e17), n_layers=3)


def test_vacuum_limit_equals_parent_te_matrix(solver):
    """With ωp = 0 the tensor operator must reduce exactly to the parent's
    TE (Neumann) Helmholtz matrix."""
    assert solver.vacuum_reference_error() < 1e-6


def test_H_hermitian_with_real_spectrum(solver):
    H = solver.build_H(1.3 * solver.r_cutoff())
    assert np.abs(H - H.conj().T).max() < 1e-9
    lam = np.linalg.eigvalsh(H)
    assert np.all(np.isreal(lam))


def test_realified_operator_doubles_the_spectrum(solver):
    """[[Re H, −Im H],[Im H, Re H]] must carry each eigenvalue of H twice —
    this is what lets the real Ry+CX ansatz reach the complex ground state."""
    H = solver.build_H(1.3 * solver.r_cutoff())
    lam_c = np.sort(np.linalg.eigvalsh(H))
    lam_r = np.sort(np.linalg.eigvalsh(solver.realify(H)))
    assert np.allclose(np.repeat(lam_c, 2), lam_r, rtol=1e-9, atol=1e-6)


def test_classical_modes_ordered_and_above_vacuum(solver):
    """Plasma (A ≻ 1 on the upper branch) must shift every cutoff upward."""
    omegas = []
    for k in range(3):
        om, _, _ = solver.solve_xmode(k=k, verbose=False)
        assert om > solver.vacuum_cutoff_seed(k)
        omegas.append(om)
    assert omegas[0] < omegas[1] < omegas[2]


def test_stop_band_raises_instead_of_returning_artifact():
    """Dense plasma + strong field: the lowest cutoffs fall inside the X-mode
    stop band, so there is no self-consistent solution on the upper branch.
    The solver must say so, not converge to a number."""
    dense = XModeTensorVQA(nx=3, ny=3, Lx=LX, Ly=LY, B0=1.0,
                           Ne_func=make_gaussian(9e18), n_layers=3)
    with pytest.raises(RuntimeError, match="stop band"):
        dense.solve_xmode(k=0, verbose=False)


def test_frozen_omega_vqe_matches_exact_ground_eigenvalue(solver):
    omega = 1.3 * solver.r_cutoff()
    lam_vqe, _, _ = solver._vqe_lambda(omega, k=0, n_restarts=3, maxiter=300,
                                       rng=np.random.default_rng(0))
    lam_exact = solver._classical_spectrum(omega)[0][0]
    assert abs(lam_vqe - lam_exact) / lam_exact < REL_TOL


def test_selfconsistent_vqe_matches_classical(solver):
    # Use more depth and budget for the new 1% field-residual criterion;
    # the former test checked only frequency and allowed a poor field through.
    solver = XModeTensorVQA(nx=2, ny=2, Lx=LX, Ly=LY, B0=0.1,
                           Ne_func=make_gaussian(1e17), n_layers=6)
    om_cl, _, _ = solver.solve_xmode(k=0, verbose=False)
    om_vqe, psi, _, _ = solver.solve_xmode_vqe(k=0, seed=3, verbose=False, maxiter_inner=600)
    assert abs(om_vqe - om_cl) / om_cl < REL_TOL
    assert solver.last_xmode_diagnostics['relative_residual'] <= 0.01
    assert psi.shape == (2**solver.n,)
    assert np.isclose(np.linalg.norm(psi), 1.0)


def test_shallow_xmode_fails_strict_field_validation():
    shallow = XModeTensorVQA(2, 2, B0=0.1, plasma_density=1e17, n_layers=1)
    with pytest.raises(RuntimeError, match='final eigenpair validation'):
        shallow.solve_xmode_vqe(seed=0, verbose=False, residual_tol=0.01,
                               maxiter_inner=80, n_restarts=2)
    assert not shallow.last_xmode_diagnostics['accepted']
    assert shallow.last_xmode_diagnostics['relative_residual'] > 0.01


def test_classical_xmode_field_has_small_nonlinear_residual(solver):
    omega, psi, _ = solver.solve_xmode(verbose=False, tol=1e-8)
    diag = solver.solution_diagnostics(omega, psi)
    assert diag['relative_residual'] < 1e-6
    assert diag['gauge_overlap'] < 1e-12


def test_xmode_honors_restart_budget_and_rejects_exhausted_outer_budget(solver, monkeypatch):
    seen = []
    def exact_inner(omega, k, **kwargs):
        seen.append(kwargs['n_restarts'])
        lam, vectors = solver._classical_spectrum(omega)
        v = vectors[:, k]
        return lam[k], np.zeros(solver.n_vqe*solver._effective_layers(k)), np.r_[v.real, v.imag]
    monkeypatch.setattr(solver, '_vqe_lambda', exact_inner)
    with pytest.raises(RuntimeError, match='exhausted max_iter'):
        solver.solve_xmode_vqe(k=0, n_restarts=4, max_iter=1, tol=1e-10, verbose=False)
    assert len(seen) >= 3
    assert set(seen) == {4}
