"""Verify same-grid frequencies and tabulate the separate fine-grid comparison."""
import pandas as pd
import numpy as np
from run import HERE, sweep, profile, GHZ
from threadpoolctl import threadpool_limits

data=pd.read_csv(HERE/'summary.csv')
fine=pd.read_csv(HERE.parent/'final_additions/grid.csv').iloc[-1]
assert (fine.Nx,fine.Ny)==(256,128)
f_fine=299792458*np.sqrt(fine['Gaussian_m-2'])/GHZ
with threadpool_limits(1):
    for (a,b,d),g in data[data.kind!='X'].groupby(['nx','ny','density_1e18']):
        s=sweep.DenseOrdinarySweepVQA(int(a),int(b),12 if d==9 else 8,mode_type='TM',Ne_func=profile(d*1e18))
        ref=s.c*np.sqrt(np.linalg.eigvalsh(s.M_dense)[:3])/GHZ
        np.testing.assert_allclose(g.ref_GHz,ref[g.k],rtol=1e-12)
t=data[(data.density_1e18==9)&(data.k==0)&data.median_GHz.notna()].copy()
t['fine_GHz']=f_fine
t['VQE_to_fine_MHz']=abs(t.median_GHz-f_fine)*1e3
t['classical_to_fine_MHz']=abs(t.ref_GHz-f_fine)*1e3
t.to_csv(HERE/'references.csv',index=False)

from scipy.sparse.linalg import eigsh
from src.reduced_basis_waveguide import omode_operator

rows=[]
with threadpool_limits(1):
    for d in (0,4.5,9):
        H=omode_operator(8,7,Ne_func=profile(d*1e18))
        vals,V=eigsh(H,k=3,sigma=0,tol=1e-12,v0=np.random.default_rng(42).normal(size=H.shape[0]))
        assert np.max(np.linalg.norm(H@V-V*vals,axis=0)/vals)<1e-9
        frequencies=299792458*np.sqrt(vals)/GHZ
        if d==9: np.testing.assert_allclose(frequencies[0],f_fine,rtol=1e-10)
        for k,f in enumerate(frequencies):
            g=data[(data.kind!='X')&(data.k==k)&(data.density_1e18==d)&data.median_GHz.notna()].copy()
            g['fine_GHz']=f
            g['VQE_minus_fine_MHz']=(g.median_GHz-f)*1000
            g['classical_minus_fine_MHz']=(g.ref_GHz-f)*1000
            rows.append(g)
pd.concat(rows).to_csv(HERE/'fine_comparison.csv',index=False)
