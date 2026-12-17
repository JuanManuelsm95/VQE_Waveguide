import numpy as np
from scripts.refine_density_vqe import NearCutoffXSweepVQA
from src.pinn_warmstart_vqe import ansatz_statevector

def test_seven_qubit_identity_extension():
    p=np.random.default_rng(8).normal(size=7*10)
    padded=np.pad(p,(0,7*16))
    np.testing.assert_allclose(ansatz_statevector(p,7,10),ansatz_statevector(padded,7,26),atol=1e-12)

def test_guarded_bracket_falls_back_when_needed():
    class Dummy:
        def r_cutoff(self): return 100.
        def vacuum_cutoff_seed(self,k): return 80.
    solver=Dummy()
    lo,hi,_=NearCutoffXSweepVQA._bracket(solver,lambda w:102.-w,0,False)
    assert lo<102.<=hi
    assert solver.selected_bracket_margin == .01
