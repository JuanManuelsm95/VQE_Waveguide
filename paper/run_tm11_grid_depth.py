"""Vacuum TM11: grid accuracy and single-start depth robustness; exact-statevector benchmark."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
from src.coldplasma_vqe_waveguide import WaveguideModeVQA
from src.pinn_warmstart_vqe import _apply_ry, _cx_perm
from qiskit.quantum_info import Statevector
OUT=P/'figdata/tm11_grid_depth.json'

def evaluator(s):
 n,L=s.n,s.n_layers
 scale=np.max(np.sum(np.abs(s.M_dense),axis=1));M=csr_matrix(s.M_dense/scale)
 gates=[]
 for l in range(L):
  gates.extend(('ry',q,l*n+q) for q in range(n))
  gates.extend(('cx',np.asarray(_cx_perm(n,q,q+1)),None) for q in range(n-1))
 def evaluate(theta):
  psi=np.zeros(2**n);psi[0]=1;post=[]
  for kind,q,i in gates:
   psi=_apply_ry(psi,n,q,theta[i]) if kind=='ry' else psi[q]
   post.append(psi)
  back=M@psi;e=float(psi@back);grad=np.zeros_like(theta)
  for (kind,q,i),state in zip(reversed(gates),reversed(post)):
   if kind=='cx':back=back[q]
   else:
    v=state.reshape(2**(n-1-q),2,2**q);d=np.empty_like(v)
    d[:,0,:]=-.5*v[:,1,:];d[:,1,:]=.5*v[:,0,:]
    grad[i]=2*np.dot(back,d.ravel())
    back=_apply_ry(back,n,q,-theta[i])
  return e,grad,psi
 return evaluate,scale

def main():
 configs=sorted(set([(q,q,4) for q in (2,3,4)]+[(3,3,L) for L in range(1,7)]))
 result={'protocol':{'mode':'vacuum TM11','Lx_m':.015,'Ly_m':.010,'seeds':list(range(20)), 'maxiter':400,'ftol':1e-12,'gtol':1e-8,'optimizer':'L-BFGS-B','backend':'exact NumPy statevector with verified adjoint gradient','restarts_per_seed':0,'success_frequency_error_discrete_max':.01,'success_residual_max':.05,'grid_layers':4,'depth_grid':[3,3]},'configurations':[]}
 for nx,ny,L in configs:
  s=WaveguideModeVQA(nx,ny,L,mode_type='TM');ev,scale=evaluator(s)
  eig=np.linalg.eigvalsh(s.M_dense);lam=float(eig[0]);fref=s.c*np.sqrt(lam)/(2*np.pi);fa=s.c/2*np.sqrt(s.Lx**-2+s.Ly**-2)
  theta=np.random.default_rng(983).uniform(-np.pi,np.pi,s.n*L)
  e,g,psi=ev(theta);qpsi=Statevector.from_instruction(s.ansatz(theta)).data
  assert np.allclose(psi,qpsi,atol=1e-12)
  assert np.isclose(e*scale,s.cost_function(theta,0,0),rtol=1e-10)
  h=1e-6;gn=[]
  for j in range(len(theta)):
   v=np.zeros(len(theta));v[j]=h;gn.append((ev(theta+v)[0]-ev(theta-v)[0])/(2*h))
  assert np.max(np.abs(g-np.array(gn)))<1e-7
  cfg={'nx':nx,'ny':ny,'layers':L,'f_analytic_Hz':fa,'f_discrete_Hz':fref,'runs':[]}
  for seed in range(20):
   t=time.perf_counter();theta=np.random.default_rng(seed).uniform(-np.pi,np.pi,s.n*L)
   opt=minimize(lambda p:ev(p)[:2],theta,jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-12,'gtol':1e-8})
   e,_,psi=ev(opt.x);energy=e*scale;f=s.c*np.sqrt(energy)/(2*np.pi)
   residual=float(np.linalg.norm(s.M_dense@psi-energy*psi)/abs(energy))
   err=abs(f-fref)/fref
   cfg['runs'].append({'seed':seed,'f_Hz':f,'analytic_relative_error':abs(f-fa)/fa,'discrete_relative_error':err,'relative_residual':residual,'success':bool(err<=.01 and residual<=.05),'nfev':int(opt.nfev),'nit':int(opt.nit),'optimizer_success':bool(opt.success),'seconds':time.perf_counter()-t})
  result['configurations'].append(cfg);OUT.write_text(json.dumps(result,indent=2))
  print(nx,ny,L,'success',sum(r['success'] for r in cfg['runs']),'/20',flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
