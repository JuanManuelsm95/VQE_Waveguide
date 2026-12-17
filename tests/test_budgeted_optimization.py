import numpy as np
import pytest
from src.budgeted_optimization import budgeted_lbfgsb
from src import XModeTensorVQA


def test_hard_cap_includes_partial_finite_difference_gradient_and_returns_observed_point():
    calls=[]
    def cost(x):
        value=float(np.sum((x-1)**2));calls.append((x.copy(),value));return value
    result=budgeted_lbfgsb(cost,[np.full(5,3.)],max_evaluations=7)
    assert result.nfev==len(calls)==7
    assert result.fun==min(v for _,v in calls)
    assert any(np.array_equal(result.x,x) and result.fun==v for x,v in calls)
    assert result.attempts[0]['termination']=='evaluation_cap'


def test_shared_cap_reserves_calls_for_each_start():
    result=budgeted_lbfgsb(lambda x:np.sum((x-.2)**2),
        [np.full(5,i) for i in (3.,4.,5.)],max_evaluations=14)
    assert result.nfev==14
    assert [r['allowance'] for r in result.attempts]==[4,5,5]
    assert sum(r['nfev'] for r in result.attempts)==14


def test_unused_calls_carry_forward_and_converged_runs_need_not_exhaust_budget():
    r=budgeted_lbfgsb(lambda x:0.,[np.zeros(2),np.zeros(2)],max_evaluations=100)
    assert r.nfev<100
    assert r.attempts[1]['allowance']==100-r.attempts[0]['nfev']
    assert r.fun==0


def test_xmode_inner_enforces_shared_cap_and_returns_consistent_raw_energy():
    s=XModeTensorVQA(2,2,B0=.1,plasma_density=1e17,n_layers=1)
    omega=1.4*s.r_cutoff()
    energy,params,state=s._vqe_lambda(omega,0,n_restarts=3,max_evaluations=37,rng=np.random.default_rng(3))
    diag=s.last_frozen_vqe_diagnostics
    assert diag['nfev']<=37 and len(diag['attempts'])==3
    physical=s._devectorise(state)
    assert energy==pytest.approx(np.vdot(physical,s.build_H(omega)@physical).real)
    assert np.isclose(np.linalg.norm(physical),1)


@pytest.mark.parametrize('cap',[0,1.5,True])
def test_invalid_caps(cap):
    with pytest.raises(ValueError):budgeted_lbfgsb(lambda x:0,[np.ones(2)],max_evaluations=cap)


def test_malformed_starts_rejected():
    for starts in ([],[np.array([np.nan])],[np.ones(2),np.ones(3)]):
        with pytest.raises(ValueError):budgeted_lbfgsb(lambda x:0,starts,max_evaluations=10)


def test_outer_solver_forwards_cap_to_each_inner_call(monkeypatch):
    s=XModeTensorVQA(2,2,B0=.1,plasma_density=1e17,n_layers=1)
    seen=[]
    def inner(omega,k,**kwargs):
        seen.append(kwargs['max_evaluations'])
        e,v=s._classical_spectrum(omega)
        return e[0],np.zeros(s._vqe_parameter_count(0)),np.concatenate([v[:,0].real,v[:,0].imag])
    monkeypatch.setattr(s,'_vqe_lambda',inner)
    s.solve_xmode_vqe(max_evaluations_inner=50,verbose=False)
    assert seen and set(seen)=={50}
