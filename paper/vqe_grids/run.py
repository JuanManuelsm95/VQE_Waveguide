from pathlib import Path
import sys, ctypes, hashlib, json
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'paper'),str(ROOT/'scripts'),str(ROOT)]
from tighten_xmode_scan import SCAN, vacuum_start, profile, NearCutoffXSweepVQA, GHZ
import scripts.plasma_sweep_statevector as sweep
from src.pinn_warmstart_vqe import ansatz_statevector

kernel=ctypes.CDLL(str(HERE/'adjoint.so')).gradient
kernel.argtypes=[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*4+[ctypes.c_int]*2+[ctypes.c_bool]
kernel.restype=None
def fast(theta,matrix,n,layers):
    x=np.zeros(1<<n)
    x[0]=1
    grad=np.empty_like(theta)
    kernel(theta,grad,x,x,n,layers,False)
    b=matrix@x
    energy=x@b
    kernel(theta,grad,x,b,n,layers,True)
    return energy,grad

def validate():
    rng=np.random.default_rng(42)
    for n,L in [(4,8),(7,26),(9,12)]:
        a=rng.normal(size=(1<<n,1<<n))
        args=rng.normal(size=n*L),a+a.T,n,L
        for v,w in zip(fast(*args),sweep.energy_gradient(*args)):
            np.testing.assert_allclose(v,w,atol=1e-11,rtol=1e-11)

sources=[Path(__file__),HERE/'adjoint.cpp',ROOT/'paper/tighten_xmode_scan.py',
         ROOT/'scripts/refine_density_vqe.py',Path(sweep.__file__),
         *(ROOT/'src'/f'{name}.py' for name in ['coldplasma_vqe_waveguide','xmode_tensor_vqe_waveguide','pinn_warmstart_vqe']),
         *(SCAN/'X_Nmax_1e+17'/f'X_p0_rank{k}.npz' for k in range(3))]
hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
meta=json.dumps(hashes,indent=2)
OUT=ROOT/'results/vqe_grids'/hashlib.sha256(meta.encode()).hexdigest()[:12]

def extraordinary(k,d,seed):
    start=vacuum_start(SCAN,k,24) if d else None
    if d: start=start+np.random.default_rng(9000+seed).normal(0,.01,start.shape)
    s=NearCutoffXSweepVQA(3,3,n_layers=24,Ne_func=profile(d*1e18) if d else None,
                          B0=.1,initial_params=start)
    w0,v,_=s.solve_xmode(k,tol=1e-12,max_iter=400,verbose=False)
    try:
        w,x,history,params=s.solve_xmode_vqe(k,tol=1e-11,max_iter=70,maxiter_inner=2500,
                                  n_restarts=2,seed=seed,verbose=False)
    except RuntimeError as err:
        return dict(ok=False,reason=str(err))
    overlap=abs(np.vdot(v,x))**2/(np.linalg.norm(v)*np.linalg.norm(x))**2
    return dict(ok=bool(overlap>.99),ref=w0/GHZ,f=w/GHZ,res=s.solution_diagnostics(w,x)['relative_residual'],
                fidelity=overlap,steps=len(history),params=params.tolist())

def ordinary(nx,ny,d,rep,budget):
    depth=12 if d==9 else 8
    s=sweep.DenseOrdinarySweepVQA(nx,ny,depth,mode_type='TM',Ne_func=profile(d*1e18))
    H=s.M_dense
    vals,V=np.linalg.eigh(H)
    scale=s.deflation_penalty()/2
    M=H.copy()
    rows=[]
    for k in range(3):
        L=depth+k
        assert L==s._effective_layers(k)
        for attempt in range(5):
            seed=10000*rep+100*k+attempt
            theta=np.random.default_rng(seed).uniform(-np.pi,np.pi,s.n*L)
            opt=minimize(fast,theta,args=(M/scale,s.n,L),jac=True,method='L-BFGS-B',
                         options=dict(maxiter=budget,ftol=1e-12,gtol=1e-8))
            x=np.real_if_close(ansatz_statevector(opt.x,s.n,L))
            lam=x@H@x
            res=np.linalg.norm(H@x-lam*x)/lam
            overlap=abs(V[:,k]@x)**2
            ok=bool(lam>0 and res<=.05 and overlap>.99 and
                    all(abs(x@y)**2<=.01 for y in s.optimized_states))
            rows.append(dict(k=k,seed=seed,ok=ok,ref=s.c*np.sqrt(vals[k])/GHZ,f=s.c*np.sqrt(lam)/GHZ,
                             res=res,fidelity=overlap,iterations=opt.nit,params=opt.x.tolist()))
            if ok:
                M+=2*scale*np.outer(x,x)
                s.optimized_states.append(x)
                break
        else: break
    return rows

def worker(job):
    path=OUT/('_'.join(map(str,job))+'.json')
    if path.exists(): return
    kind,a,b,d,rep=job
    sweep.energy_gradient=fast
    rows=ordinary(a,b,d,rep,6000 if kind=="long" else 1200) if kind!="X" else [dict(k=a,seed=rep,**extraordinary(a,d,rep))]
    path.write_text(json.dumps(dict(job=job,rows=rows)))
    print(job,[r['k'] for r in rows if r['ok']],flush=True)

if __name__=='__main__':
    with threadpool_limits(1):
        validate()
        OUT.mkdir(exist_ok=True,parents=True)
        (OUT/'metadata.json').write_text(meta)
        worker(('O',2,2,9,0))
        jobs=[('X',k,3,d,i) for i in range(5) for k,d in enumerate([1.35,3.6,4.05])]
        jobs+=[('X',k,3,0,i) for i in range(5) for k in range(3)]
        jobs+=[('O',a,b,d,i) for i in range(10) for a,b in [(2,2),(3,2),(3,3),(4,3),(4,4),(5,4)]
               for d in ([0,4.5,9] if a==4 and b==3 else [0,9])]
        jobs=[("long",5,4,9,i) for i in range(10)]+jobs
        with Pool(7) as pool:
            list(pool.imap_unordered(worker,jobs))
