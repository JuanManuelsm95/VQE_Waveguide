"""Reconstruct retained states independently of the optimizer kernel."""
import json
import numpy as np
from qiskit.quantum_info import Statevector
from run import OUT, sweep, profile, NearCutoffXSweepVQA, GHZ
from threadpoolctl import threadpool_limits

with threadpool_limits(1):
    count=0
    for p in OUT.glob('*_*.json'):
        job=json.loads(p.read_text())
        kind,a,b,d,rep=job['job']
        if kind!='X':
            s=sweep.DenseOrdinarySweepVQA(a,b,12 if d==9 else 8,mode_type='TM',Ne_func=profile(d*1e18))
        for row in job['rows']:
            if not row['ok']:continue
            k=row['k']
            theta=np.array(row['params'])
            if kind=='X':
                x=NearCutoffXSweepVQA(3,3,n_layers=24,Ne_func=profile(d*1e18) if d else None,B0=.1)
                v=x._devectorise(x._vqe_state(theta,k))
                w=row['f']*GHZ
                res=x.solution_diagnostics(w,v)['relative_residual']
            else:
                v=Statevector.from_instruction(s.ansatz(theta,k)).data
                lam=np.vdot(v,s.M_dense@v).real
                np.testing.assert_allclose(s.c*np.sqrt(lam)/GHZ,row['f'],rtol=1e-12)
                res=np.linalg.norm(s.M_dense@v-lam*v)/lam
            np.testing.assert_allclose(res,row['res'],atol=1e-10)
            count+=1
    print(count,'accepted states verified')
