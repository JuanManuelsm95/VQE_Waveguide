import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from src import WaveguideModeVQA, XModeTensorVQA
from src.measurement_resources import ordinary_measurement_budget, allocate_measurement_shots


@pytest.mark.parametrize('mode_type', ['TM', 'TE'])
@pytest.mark.parametrize('plasma', [False, True])
def test_group_means_match_dense_energy_for_complex_states(mode_type, plasma):
    s = WaveguideModeVQA(2, 2, 1, mode_type=mode_type,
        Ne_func=(lambda x,y: 1e18*(1+x/.015+y/.010)) if plasma else None)
    rng = np.random.default_rng(5)
    state = rng.normal(size=16)+1j*rng.normal(size=16)
    state /= np.linalg.norm(state)
    report = ordinary_measurement_budget(s, state)
    assert report.energy == pytest.approx(np.vdot(state,s.M_dense@state).real)
    assert len(report.labels) == 8+int(plasma)
    assert report.total_shots == sum(report.allocated_shots) == 32768
    assert report.allocated_standard_error <= report.uniform_standard_error
    assert report.continuous_lower_bound <= report.allocated_standard_error*(1+1e-12)


def test_variances_match_actual_measurement_outcomes_including_group_covariance():
    s = WaveguideModeVQA(2, 2, 1)
    qc = s.ansatz(np.array([.2, .6, -.7, 1.2]))
    state = Statevector(qc).data
    report = ordinary_measurement_budget(s,state)
    for i,spec in enumerate(s._shot_meas_specs):
        circuit = qc.copy()
        if i >= 2:
            circuit = s.apply_transform(circuit, 'V' if i < 5 else 'W')
        for q in spec['h_qubits']:
            circuit.h(q)
        probs = Statevector(circuit).probabilities()
        outcomes = np.array([s._expectation_from_counts({j:1},spec['terms']) for j in range(16)])
        mean = probs@outcomes
        var = probs@((outcomes-mean)**2)
        assert report.means[i] == pytest.approx(mean, abs=1e-8)
        assert report.single_shot_variances[i] == pytest.approx(var, rel=1e-12, abs=1e-6)


def test_uniform_plasma_is_a_known_shift_with_zero_sampling_variance():
    s = WaveguideModeVQA(2,2,1,plasma_density=1e18)
    r = ordinary_measurement_budget(s,np.full(16,.25),total_shots=900)
    assert r.single_shot_variances[-1] == 0
    assert r.allocated_shots[-1] == 1


@pytest.mark.parametrize('v,budget', [([0,0,0],13),([0,1,100],30),([1,4,9],6),([1e-100,1e100],100)])
def test_allocation_preserves_budget_and_never_worsens_equal_baseline(v,budget):
    n = allocate_measurement_shots(v,budget)
    uniform = np.full(len(v),budget//len(v)); uniform[:budget%len(v)] += 1
    assert np.all(n >= 1) and sum(n) == budget
    assert np.sum(np.array(v)/n) <= np.sum(np.array(v)/uniform)


@pytest.mark.parametrize('v,budget', [([],1),([-1,2],10),([np.nan],10),([1,2],1),([1],2.5)])
def test_invalid_allocation(v,budget):
    with pytest.raises(ValueError):
        allocate_measurement_shots(v,budget)


def test_no_exact_eigenpairs_needed_and_invalid_states_rejected(monkeypatch):
    s = WaveguideModeVQA(2,2,1)
    def forbidden(*args,**kwargs):
        raise AssertionError('No eigensolve is needed for measurement accounting')
    monkeypatch.setattr(np.linalg,'eigh',forbidden)
    monkeypatch.setattr(np.linalg,'eigvalsh',forbidden)
    ordinary_measurement_budget(s,np.full(16,.25))
    for state in (np.ones(16),np.ones(3),np.full(16,np.nan)):
        with pytest.raises(ValueError):
            ordinary_measurement_budget(s,state)


def test_xmode_operator_cannot_be_misreported_as_ordinary_measurements():
    s = XModeTensorVQA(2,2,1,B0=.1,plasma_density=1e17)
    with pytest.raises(ValueError,match='ordinary'):
        ordinary_measurement_budget(s,np.full(16,.25))
