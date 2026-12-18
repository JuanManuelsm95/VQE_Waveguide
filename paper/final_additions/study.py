"""Classical fine-grid references for the grid study: writes grid.csv.

The lowest TM eigenvalue of the O-mode operator, in vacuum and with the
Gaussian plasma at 9e18 m^-3, on 2^(n+1) x 2^n grids for n = 2..7 (up to
256 x 128), by sparse shift-invert diagonalisation. No VQE.

Run from the repository root:  python paper/final_additions/study.py
"""
from pathlib import Path
import sys
import csv
import numpy as np
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

out = Path(__file__).resolve().parent
sys.path[:0] = [str(out.parent), str(out.parent.parent)]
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


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        study()
