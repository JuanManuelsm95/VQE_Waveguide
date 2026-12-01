import numpy as np
import pytest
from src import WaveguideModeVQA, XModeTensorVQA, sample_adaptive_objective

P=np.array([.2,.6,-.7,1.2])


def test_adaptive_opt_in_preserves_budget_and_rng_reproducibility():
    solvers=[WaveguideModeVQA(2,2,1,simulation='shots',seed=41) for _ in range(2)]
    sequences=[]
    for s in solvers:
        s.set_shot_allocation('adaptive',total_shots=4096,pilot_shots=32)
        sequences.append([s.cost_function(P,0,0) for _ in range(3)])
        report=s.last_adaptive_measurement
        assert report.total_shots == 4096
        assert sum(report.pilot_shots) == 8*32
        assert np.all(report.production_shots >= 2)
        assert report.estimated_standard_error > 0
        s.set_shot_allocation('equal')
        assert s._adaptive_shot_config is None
    assert sequences[0] == sequences[1]
    assert len(set(sequences[0])) > 1


def test_includes_plasma_and_deflation_with_no_exact_fallback(monkeypatch):
    s=WaveguideModeVQA(2,2,1,extra_layers_per_mode=0,plasma_density=1e18,seed=3)
    s.optimized_circuits.append(s.ansatz(P))
    def forbidden(*a,**kw):
        raise AssertionError('No exact state or eigenpair may choose allocation')
    monkeypatch.setattr(s,'_cost_function_statevector',forbidden)
    monkeypatch.setattr(np.linalg,'eigh',forbidden)
    r=sample_adaptive_objective(s,P,1,1000,total_shots=4096,pilot_shots=16)
    assert len(r.labels)==10 and r.labels[-1]=='overlap_0'
    assert r.pilot_variances[-1]==0 and r.pilot_variances[-2]==0
    assert r.total_shots==4096
    s.optimized_circuits.clear()
    with pytest.raises(ValueError,match='preparation circuits'):
        sample_adaptive_objective(s,P,1,1000)


def test_te_constant_gauge_penalty_is_sampled():
    s=WaveguideModeVQA(2,2,1,mode_type='TE',seed=2)
    r=sample_adaptive_objective(s,np.full(4,np.pi/2),beta=s.deflation_penalty(),total_shots=4096,pilot_shots=16)
    assert r.labels[-1]=='gauge' and r.total_shots==4096
    assert r.value == pytest.approx(s.deflation_penalty(),rel=.03)


def test_production_only_estimate_and_per_pub_shots():
    # Force different pilot and production outcomes to detect accidental pooling.
    from types import SimpleNamespace as NS
    s=WaveguideModeVQA(2,2,1)
    calls=[]
    class Sampler:
        def run(self,pubs,shots=None):
            calls.append((pubs,shots))
            counts_list=([{0:shots} for _ in pubs] if len(calls)==1 else [{15:p[2]} for p in pubs])
            results=[NS(data=NS(meas=NS(get_int_counts=lambda counts=counts: counts))) for counts in counts_list]
            return NS(result=lambda:results)
    s.sampler=Sampler()
    r=sample_adaptive_objective(s,P,total_shots=1000,pilot_shots=8)
    expected=2/s.dx**2+2/s.dy**2+sum(s._expectation_from_counts({15:1},v['terms']) for v in s._shot_meas_specs)
    assert r.value==pytest.approx(expected)
    assert calls[0][1]==8 and calls[1][1] is None
    assert sum(p[2] for p in calls[1][0])+8*8==1000
    assert np.any(r.allocation_variances>r.pilot_variances)


@pytest.mark.parametrize('kwargs',[dict(total_shots=10),dict(pilot_shots=1),dict(total_shots=1.5),dict(k=-1),dict(beta=np.nan)])
def test_invalid_budgets_and_objective_inputs(kwargs):
    s=WaveguideModeVQA(2,2,1)
    with pytest.raises(ValueError):
        sample_adaptive_objective(s,P,**kwargs)


def test_xmode_rejected_and_configuration_validation():
    s=XModeTensorVQA(2,2,1,B0=.1)
    with pytest.raises(ValueError,match='ordinary'):
        s.set_shot_allocation('adaptive')
    s=WaveguideModeVQA(2,2,1)
    with pytest.raises(ValueError): s.set_shot_allocation('bad')
    with pytest.raises(ValueError): s.set_shot_allocation('adaptive',pilot_shots=True)
