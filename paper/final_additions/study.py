"""Run from repository root with .venv/bin/python paper/final_additions/study.py."""
from pathlib import Path
import sys
import csv
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

out = Path(__file__).resolve().parent
sys.path[:0] = [str(out.parent), str(out.parent.parent)]
from run_tm11_grid_depth import evaluator, WaveguideModeVQA
from src.reduced_basis_waveguide import omode_operator

def profile(peak):
    return lambda x,y: peak*1e18*np.exp(-8*((x/.015-.5)**2+(y/.010-.5)**2))

def frequency(lam):
    return 299792458*np.sqrt(lam)/(2*np.pi)

def study():
    with (out/'grid.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['Nx','Ny','q','TM11_m-2','Gaussian_m-2'])
        for n in range(2,8):
            values = []
            for peak in (0,9):
                matrix = omode_operator(n+1,n,Ne_func=profile(peak))
                lam, state = eigsh(matrix,k=1,sigma=0,tol=1e-12,v0=np.ones(matrix.shape[0]))
                assert np.linalg.norm(matrix@state-state*lam)/lam[0] < 1e-9
                values.append(lam[0])
            print(n,values,frequency(np.array(values)),flush=True)
            writer.writerow([2**(n+1),2**n,2*n+1,*values])
    with (out/'starts.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['peak_1e18','seed','reference_Hz','frequency_Hz','residual','iterations','accepted'])
        for peak in (0,4.5,9):
            density = profile(peak)
            s = WaveguideModeVQA(4,3,12,mode_type='TM',Ne_func=density)
            assert np.allclose(s.M_dense,omode_operator(4,3,Ne_func=density).toarray())
            ref = frequency(np.linalg.eigvalsh(s.M_dense)[0])
            ev, scale = evaluator(s)
            for seed in range(10):
                x = np.random.default_rng(seed).uniform(-np.pi,np.pi,s.n*s.n_layers)
                opt = minimize(lambda p:ev(p)[:2],x,jac=True,method='L-BFGS-B',
                               options=dict(maxiter=1200,ftol=1e-12,gtol=1e-8))
                e,_,psi = ev(opt.x)
                lam = e*scale
                residual = np.linalg.norm(s.M_dense@psi-lam*psi)/lam
                writer.writerow([peak,seed,ref,frequency(lam),residual,opt.nit,int(lam>0 and residual<=.05)])
                f.flush()

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        study()
