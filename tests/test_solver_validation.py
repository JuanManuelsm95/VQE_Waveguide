import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from qiskit.quantum_info import Statevector
from src import WaveguideModeVQA, WarmStartVQA


def constant_params(s):
    p = np.zeros(s.n*s._effective_layers(0)); p[-s.n:] = np.pi/2
    return p


def test_te_null_state_is_penalized_but_raw_energy_is_zero():
    s = WaveguideModeVQA(2, 2, 2, mode_type='TE')
    p = constant_params(s); beta = s.deflation_penalty()
    assert abs(s.cost_function(p, 0, 0)) < 1e-8
    assert s.cost_function(p, 0, beta) == pytest.approx(beta)


def test_te_failed_attempts_do_not_store_null_mode(monkeypatch):
    s = WaveguideModeVQA(2, 2, 2, mode_type='TE')
    p = constant_params(s)
    monkeypatch.setattr('src.coldplasma_vqe_waveguide.minimize',
        lambda *a, **kw: OptimizeResult(x=p, fun=0.0))
    with pytest.raises(RuntimeError, match='no state was stored'):
        s.optimize_mode(0, max_attempts=2, verbose=False)
    assert not s.optimized_states and not s.optimized_circuits and not s.eigenvalues


@pytest.mark.parametrize('lengths', [(0.003, 0.002), (15., 10.)])
def test_penalty_removes_previous_mode_at_different_scales(lengths):
    s = WaveguideModeVQA(2, 2, 2, Lx=lengths[0], Ly=lengths[1])
    eigs, v = np.linalg.eigh(s.M_dense)
    deflated = s.M_dense + s.deflation_penalty()*np.outer(v[:, 0], v[:, 0])
    assert np.linalg.eigvalsh(deflated)[0] == pytest.approx(eigs[1])


def test_returned_energy_is_raw_and_subunit_physical_modes_are_allowed(monkeypatch):
    s = WaveguideModeVQA(2, 2, 2, Lx=15., Ly=10.)
    e, p, _ = s.optimize_mode(0, seed=0, verbose=False)
    psi = Statevector(s.ansatz(p, 0)).data
    assert 0 < e < 1
    assert e == pytest.approx(np.vdot(psi, s.M_dense @ psi).real)
    assert s.last_optimization_diagnostics[-1]['relative_residual'] < .05


def test_modes_must_be_solved_in_order():
    s = WaveguideModeVQA(2, 2, 2)
    with pytest.raises(ValueError, match='in order'):
        s.optimize_mode(1)


@pytest.mark.parametrize('value', [-1., float('nan'), float('inf')])
def test_invalid_eigenvalues_cannot_be_hidden_by_frequency_conversion(value):
    s = WaveguideModeVQA(2, 2, 2)
    with pytest.raises(ValueError):
        s.compute_cutoff_frequency(value)


def test_warm_start_uses_shared_solver_and_stores_preparation_circuit():
    class Predictor:
        def predict(self, **kw):
            return np.random.default_rng(0).uniform(-np.pi, np.pi, 8)
    s = WarmStartVQA(2, 2, 2, predictor=Predictor())
    s.optimize_mode(0, verbose=False)
    assert len(s.optimized_circuits) == 1
    assert s.last_optimization_diagnostics[-1]['accepted']


def test_excited_mode_returns_raw_energy_not_optimizer_objective(monkeypatch):
    s = WaveguideModeVQA(2, 2, 2)
    s.M_dense = np.eye(16)
    # Consistent synthetic identity Hamiltonian with a small prior-state overlap.
    monkeypatch.setattr(s, 'cost_function', lambda params, k, beta: 1. + beta*.0001)
    previous = np.zeros(16); previous[0] = .01; previous[1] = np.sqrt(1-.01**2)
    s.optimized_states.append(previous)
    p = np.zeros(s.n*s._effective_layers(1))
    monkeypatch.setattr('src.coldplasma_vqe_waveguide.minimize',
        lambda *a, **kw: OptimizeResult(x=p, fun=123.))
    energy, _, _ = s.optimize_mode(1, max_attempts=1, verbose=False)
    assert energy == pytest.approx(1.)
    assert s.cost_function(p, 1, s.deflation_penalty()) > energy
