"""Refine the classical X cutoffs at fixed physical densities and spectral ranks."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits
from run import HERE, profile, GHZ
from src.xmode_tensor_vqe_waveguide import XModeTensorVQA

class SparseReference(XModeTensorVQA):
    def __init__(self,n,d):
        # Only the classical tensor operator is needed on the larger meshes.
        self.nx=self.ny=n
        N=2**n
        self.dx,self.dy=.015/N,.010/N
        self.c,self.qe,self.me,self.eps0=299792458,1.602176634e-19,9.1093837015e-31,8.8541878128e-12
        self.omega_c=self.qe*.1/self.me
        self.Ne_func_x=profile(d*1e18)
        self.wp2_flat=self._compute_wp2()
        self.wp2_max=self.wp2_flat.max()
        self.plasma_enabled=bool(d)
        self.Dx=sparse.kron(sparse.eye(N),self._forward_difference(n,self.dx),format='csr')
        self.Dy=sparse.kron(self._forward_difference(n,self.dy),sparse.eye(N),format='csr')
        self.start=np.random.default_rng(42).standard_normal(N*N)

    def build_H(self,w):
        xx,xy=map(sparse.diags,self.tensor_A(w))
        x,y=self.Dx,self.Dy
        H=x.T@(xx@x+xy@y)+y.T@(xx@y-xy@x)
        return (H+H.getH())*.5

    def _classical_spectrum(self,w):
        H=self.build_H(w)
        vals,v=eigsh(H,k=5,sigma=-1e4,tol=1e-12,v0=self.start)
        order=np.argsort(vals)
        assert abs(vals[order[0]])<1e-3 and vals[order[1]]>1
        idx=order[1:]
        return vals[idx],v[:,idx]

def main():
    data=pd.read_csv(HERE/'summary.csv')
    rows=[]
    for n in (2,3,4,5,6):
        for d,k,ref in data.loc[data.kind=='X',['density_1e18','k','ref_GHz']].itertuples(index=False,name=None):
            s=SparseReference(n,d)
            if n<=3:
                dense=XModeTensorVQA(n,n,B0=.1,Ne_func=profile(d*1e18))
                np.testing.assert_allclose(s.build_H(ref*GHZ).toarray(),dense.build_H(ref*GHZ),atol=1e-7)
            if n==2:continue
            w,v,_=s.solve_xmode(k,tol=1e-11,verbose=False)
            lam=(w/s.c)**2
            res=np.linalg.norm(s.build_H(w)@v-lam*v)/lam
            assert res<1e-7 and w>s.r_cutoff()
            if n==3:np.testing.assert_allclose(w/GHZ,ref,rtol=1e-9)
            rows.append([2**n,d,k,w/GHZ,res,s.r_cutoff()/GHZ])
            print(rows[-1],flush=True)
    pd.DataFrame(rows,columns=['N','density_1e18','k','GHz','residual','R_GHz']).to_csv(HERE/'x_refinement.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(1):main()
