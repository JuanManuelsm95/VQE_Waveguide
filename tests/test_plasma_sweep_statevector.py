"""Validate the analytic simulation used by notebook 05 (formerly 22) against circuit energies."""
import numpy as np
from qiskit.quantum_info import Statevector
from scripts.plasma_sweep_statevector import energy_gradient, DenseOrdinarySweepVQA, AdjointXSweepVQA
from src.coldplasma_vqe_waveguide import WaveguideModeVQA

def test_adjoint_matches_parameter_shift():
    rng=np.random.default_rng(52)
    for n,layers in [(4,3),(7,2)]:
        a=rng.normal(size=(2**n,2**n)); matrix=(a+a.T)/2
        params=rng.uniform(-2,2,n*layers)
        _,grad=energy_gradient(params,matrix,n,layers)
        shift=[]
        for j in range(len(params)):
            p=params.copy();m=params.copy();p[j]+=np.pi/2;m[j]-=np.pi/2
            shift.append((energy_gradient(p,matrix,n,layers)[0]-energy_gradient(m,matrix,n,layers)[0])/2)
        np.testing.assert_allclose(grad,shift,atol=2e-12)

def test_ordinary_energy_matches_qiskit():
    s=DenseOrdinarySweepVQA(4,3,n_layers=2,Ne_func=lambda x,y:1e17)
    p=np.random.default_rng(42).uniform(-2,2,14)
    exact=Statevector(s.ansatz(p)).data
    value,grad=energy_gradient(p,s.M_dense,s.n,2)
    np.testing.assert_allclose(value,np.vdot(exact,s.M_dense@exact).real,rtol=1e-13)
    np.testing.assert_allclose(s.cost_function(p,0,0),WaveguideModeVQA._cost_function_statevector(s,p,0,0),rtol=1e-13)

def test_x_energy_matches_realified_circuit():
    s=AdjointXSweepVQA(3,3,n_layers=2,plasma_density=1e17,B0=.1)
    w,_,_=s.solve_xmode(verbose=False)
    h=s.realify(s.build_H(w))
    p=np.random.default_rng(43).uniform(-2,2,14)
    state=s._vqe_state(p,0)
    value,_=energy_gradient(p,h,7,2)
    np.testing.assert_allclose(value,state@h@state,rtol=1e-13)
