"""Paper benchmarks using the unmodified public WaveguideModeVQA solver."""
from pathlib import Path
import sys,json,time,hashlib,argparse
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
from src.coldplasma_vqe_waveguide import WaveguideModeVQA
GRIDS=[(2,2),(3,2),(3,3),(4,3),(4,4),(5,4)]
OUT=P/'figdata/native_solver_benchmark.json'
PROTOCOL={'solver':'WaveguideModeVQA.optimize_mode','method':'L-BFGS-B','backend':'statevector','grids':GRIDS,'layers':list(range(1,12)),'seeds':list(range(10)),'max_attempts':1,'maxiter':400,'residual_tol':.05,'overlap_tol':.001,'frequency_tol':.01,'Lx':.015,'Ly':.010,'source_sha256':hashlib.sha256((P.parent/'src/coldplasma_vqe_waveguide.py').read_bytes()).hexdigest()}

def run_trial(mode,nx,ny,layers,seed):
    solver=WaveguideModeVQA(nx=nx,ny=ny,n_layers=layers,mode_type=mode,Lx=.015,Ly=.010,simulation='statevector')
    eig=np.linalg.eigvalsh(solver.M_dense)
    target=float(eig[0 if mode=='TM' else 1])
    reference=solver.compute_cutoff_frequency(target)
    analytical=solver.c/2*np.sqrt(solver.Lx**-2+(solver.Ly**-2 if mode=='TM' else 0))
    started=time.perf_counter();error=None;accepted=False;history=[]
    try:
        energy,parameters,history=solver.optimize_mode(0,method='L-BFGS-B',max_attempts=1,maxiter=400,residual_tol=.05,overlap_tol=.001,seed=seed,verbose=False)
        accepted=True
    except RuntimeError as exc:
        error=str(exc)
        if not solver.last_optimization_diagnostics: raise
        energy=solver.last_optimization_diagnostics[-1].get('energy')
    frequency=solver.compute_cutoff_frequency(energy) if energy is not None and np.isfinite(energy) and energy>0 else None
    relative=abs(frequency-reference)/reference if frequency else None
    return {'mode':mode,'nx':nx,'ny':ny,'layers':layers,'seed':seed,'energy':energy,'f_Hz':frequency,'f_discrete_Hz':reference,'f_analytic_Hz':analytical,'analytic_relative_error':abs(frequency-analytical)/analytical if frequency else None,'discrete_relative_error':relative,'solver_accepted':accepted,'success':bool(accepted and relative is not None and relative<=.01),'seconds':time.perf_counter()-started,'diagnostics':solver.last_optimization_diagnostics,'history':history,'error':error}

def run_benchmark(limit=None):
    data=json.loads(OUT.read_text()) if OUT.exists() else {'protocol':PROTOCOL,'runs':[]}
    if json.loads(json.dumps(data['protocol']))!=json.loads(json.dumps(PROTOCOL)):raise ValueError('Protocol changed: preserve the old cache and use a new file.')
    done={(r['mode'],r['nx'],r['ny'],r['layers'],r['seed']) for r in data['runs']};count=0
    # Grid-accuracy runs first, then the remaining depth-study runs.
    jobs=[(m,a,b,11,s) for m in ['TM','TE'] for a,b in GRIDS for s in range(10)]
    jobs += [('TM',a,b,L,s) for a,b in GRIDS for L in range(1,11) for s in range(10)]
    for key in jobs:
        if key in done:continue
        r=run_trial(*key);data['runs'].append(r)
        tmp=OUT.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(OUT)
        print(f'{len(data["runs"])}/720 {key}: success={r["success"]} time={r["seconds"]:.1f}s',flush=True)
        count+=1
        if limit is not None and count>=limit:break
    return data
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int);args=parser.parse_args()
    with threadpool_limits(limits=1):run_benchmark(args.limit)

