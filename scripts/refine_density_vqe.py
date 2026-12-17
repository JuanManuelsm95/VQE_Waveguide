"""Targeted, fully recorded VQE reruns for notebook 22 density figures."""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plasma_sweep_statevector import DenseOrdinarySweepVQA, AdjointXSweepVQA
from src.pinn_warmstart_vqe import ansatz_statevector

LX,LY=.015,.010

def profile(peak):
    return lambda x,y: peak*np.exp(-.5*((x-LX/2)/(LX/4))**2-.5*((y-LY/2)/(LY/4))**2)

def dump(path,data):
    path.write_text(json.dumps(data,indent=2,default=lambda x: x.item() if isinstance(x,np.generic) else x.tolist()))

def ordinary_rerun(base,out):
    """Keep trying fresh random starts; freeze only already validated lower modes."""
    dest=out/'O_mode2'
    dest.mkdir(parents=True,exist_ok=True)
    result=dest/'accepted.json'
    if result.exists(): return json.loads(result.read_text())
    lower=base/'retries_0ed7425b05ae'/'O_Nmax_9e+18'
    templates=DenseOrdinarySweepVQA(4,3,n_layers=12,Ne_func=profile(9e18))
    lowerdata=[np.load(lower/f'O_p20_rank{k}.npz') for k in [0,1]]
    attempt=0
    while True:
        attempt+=1
        depth=12+8*((attempt-1)//5)
        seed=910000+attempt
        record=dest/f'attempt_{attempt:03d}.json'
        if record.exists():
            saved=json.loads(record.read_text())
            if saved['status']=='accepted': dump(result,saved); return saved
            continue
        solver=DenseOrdinarySweepVQA(4,3,n_layers=depth,Ne_func=profile(9e18))
        for k,data in enumerate(lowerdata):
            solver.optimized_states.append(data['psi'].copy())
            solver.optimized_circuits.append(templates.ansatz(data['params'],k))
            solver.eigenvalues.append(float(np.vdot(data['psi'],solver.M_dense@data['psi']).real))
        ev,vv=np.linalg.eigh(solver.M_dense)
        refidx=np.flatnonzero(ev>1)[2]
        refw=solver.c*np.sqrt(ev[refidx])
        row=dict(kind='O',limit=9e18,point=20,parameter=9e18,branch=2,rank=2,
                 seed=seed,layers_base=depth,attempt=attempt,status='failed',
                 initial_status='wrong_or_mixed_mode',stage='targeted retry',maxiter=2500)
        print(f'O mode 2 attempt {attempt}: {depth+2} layers, seed {seed}',flush=True)
        start=time.perf_counter()
        try:
            lam,params,history=solver.optimize_mode(2,seed=seed,max_attempts=1,maxiter=2500,
                residual_tol=.05,overlap_tol=.01,verbose=False)
            psi=solver.optimized_states[-1]
            w=solver.c*np.sqrt(lam)
            overlap=float(abs(np.vdot(vv[:,refidx],psi))**2)
            residual=float(np.linalg.norm(solver.M_dense@psi-lam*psi)/lam)
            row.update(status='accepted' if overlap>=.95 else 'wrong_or_mixed_mode',
                omega=w,f_GHz=w/(2*np.pi*1e9),raw_energy=float(lam),
                frequency_error_pct=100*abs(w-refw)/refw,field_residual_pct=100*residual,
                squared_overlap=overlap,diagnostics=solver.last_optimization_diagnostics)
            np.savez_compressed(record.with_suffix('.npz'),params=params,psi=psi,history=history)
        except RuntimeError as exc:
            row.update(reason=str(exc),diagnostics=solver.last_optimization_diagnostics)
        row['seconds']=time.perf_counter()-start
        dump(record,row)
        print('  ',row['status'],row.get('frequency_error_pct'),row.get('field_residual_pct'),flush=True)
        if row['status']=='accepted':
            dump(result,row)
            return row


def select_x_targets(base):
    frame=pd.read_csv(base/'X_Nmax_9e+18_classical.csv')
    targets=[]
    for branch in range(3):
        valid=frame[(frame.branch==branch)&(frame.status=='available')&(frame.parameter>0)].copy()
        valid['fractional_gap']=(valid.f_GHz-valid.R_GHz)/valid.f_GHz
        # Closest available sample to an 8% frequency gap; avoid the singular edge itself.
        row=valid.iloc[np.argmin(abs(valid.fractional_gap-.08))]
        targets.append(dict(branch=branch,rank=int(row['rank']),point=int(row.point),
            density=float(row.parameter),reference_GHz=float(row.f_GHz),R_GHz=float(row.R_GHz),
            fractional_gap=float(row.fractional_gap)))
    return targets


class NearCutoffXSweepVQA(AdjointXSweepVQA):
    """Same nonlinear solve, with a guarded lower bracket and a VQE warm start."""
    def __init__(self,*args,initial_params=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.initial_params=initial_params
        self.frozen_history=[]
    def _vqe_lambda(self,omega,k,x0=None,**kwargs):
        if x0 is None: x0=self.initial_params
        lam,params,state=super()._vqe_lambda(omega,k,x0=x0,**kwargs)
        psi=self._devectorise(state)
        diagnostics=self.solution_diagnostics(omega,psi)
        self.frozen_history.append(dict(omega=float(omega),raw_energy=float(lam),
            relative_residual=diagnostics['relative_residual'],
            evaluations=self.last_frozen_vqe_diagnostics['nfev']))
        return lam,params,state
    def _bracket(self,g,k,verbose):
        # Observed sign checks are essential; do not assume approximate VQE signs.
        for margin in [.04,.02,.01,.001,.000001]:
            lo=max(self.r_cutoff()*(1+margin),self.vacuum_cutoff_seed(k))
            value=g(lo)
            if value>0:
                self.selected_bracket_margin=margin
                return lo,lo+value,[lo,lo+value]
        raise RuntimeError('No observed lower sign bracket above the R cutoff.')


def vacuum_start(base,rank,depth):
    checkpoint=base/'X_Nmax_1e+17'/f'X_p0_rank{rank}.npz'
    params=np.load(checkpoint)['params']
    old_layers=len(params)//7
    layers=depth+rank
    if layers<old_layers or (layers-old_layers)%8:
        raise ValueError('Add a multiple of eight zero-angle HEA layers to preserve this seven-qubit state.')
    padded=np.pad(params,(0,7*layers-len(params)))
    np.testing.assert_allclose(ansatz_statevector(padded,7,layers),
                               ansatz_statevector(params,7,old_layers),atol=1e-12)
    return padded


def x_near_cutoff(base,out,target):
    rank=target['rank']; peak=target['density']
    dest=out/f'X_mode{rank}_near_cutoff'
    dest.mkdir(parents=True,exist_ok=True)
    accepted=dest/'accepted.json'
    if accepted.exists(): return json.loads(accepted.read_text())
    latest=None
    for attempt,depth in enumerate([24,32],start=1):
        path=dest/f'attempt_{attempt:03d}.json'
        if path.exists():
            latest=json.loads(path.read_text())
            if latest['status']=='accepted': dump(accepted,latest); return latest
            continue
        params0=vacuum_start(base,rank,depth)
        solver=NearCutoffXSweepVQA(3,3,n_layers=depth,Ne_func=profile(peak),B0=.1,
                                 initial_params=params0)
        # Classical reference is validation only; it is not used to seed parameters or the root.
        refw,refpsi,_=solver.solve_xmode(rank,tol=1e-10,max_iter=100,verbose=False)
        seed=920000+rank*100+attempt
        row=dict(kind='X',limit=9e18,point=target['point'],parameter=peak,branch=rank,rank=rank,
            seed=seed,layers_base=depth,attempt=attempt,status='failed',stage='near R cutoff',
            target=target,maxiter_inner=2500,n_restarts=2,
            initial_state='previously accepted vacuum VQE; zero-angle identity extension',
            bracket_margins=[.04,.02,.01,.001,.000001])
        print(f'X mode {rank}, density={peak:.4g}, {depth+rank} layers, attempt {attempt}',flush=True)
        start=time.perf_counter()
        try:
            w,psi,history,params=solver.solve_xmode_vqe(rank,tol=1e-4,max_iter=30,
                maxiter_inner=2500,n_restarts=2,seed=seed,verbose=False,residual_tol=.01,overlap_tol=.001)
            diag=solver.solution_diagnostics(w,psi)
            overlap=float(abs(np.vdot(refpsi,psi))**2)
            row.update(status='accepted' if overlap>=.95 else 'wrong_or_mixed_mode',
                omega=w,f_GHz=w/(2*np.pi*1e9),raw_energy=diag['raw_energy'],
                frequency_error_pct=100*abs(w-refw)/refw,
                field_residual_pct=100*diag['relative_residual'],squared_overlap=overlap,
                diagnostics=diag)
            np.savez_compressed(path.with_suffix('.npz'),psi=psi,params=params,history=history)
        except RuntimeError as exc:
            row.update(reason=str(exc),diagnostics=getattr(solver,'last_xmode_diagnostics',None))
        row['seconds']=time.perf_counter()-start
        row['frozen_history']=solver.frozen_history
        row['selected_bracket_margin']=getattr(solver,'selected_bracket_margin',None)
        dump(path,row)
        print('  ',row['status'],row.get('frequency_error_pct'),row.get('field_residual_pct'),flush=True)
        latest=row
        if row['status']=='accepted': dump(accepted,row); return row
    return latest


def run_refinement(base,only='all'):
    base=Path(base)
    settings=dict(version=2,O='repeat fresh seeds until accepted',X_target_gap=.08,
        X_base_depths=[24,32],X_maxiter_inner=2500,X_restarts=2,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out=base/'targeted_refinement'
    out.mkdir(exist_ok=True)
    if (out/'settings.json').exists():
        previous=json.loads((out/'settings.json').read_text())
        dump(out/('settings_'+previous['source_sha256'][:12]+'.json'),previous)
    dump(out/'settings.json',settings)
    rows=[]
    if only in ('all','O'): rows.append(ordinary_rerun(base,out))
    targets=select_x_targets(base)
    dump(out/'X_targets.json',targets)
    print('X targets:',targets,flush=True)
    if only in ('O','select'): return rows
    for target in targets:
        rows.append(x_near_cutoff(base,out,target))
        pd.DataFrame(rows).drop(columns=['diagnostics','frozen_history'],errors='ignore').to_csv(out/'summary.csv',index=False)
    return rows

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--only',default='all')
    args=parser.parse_args()
    run_refinement(args.base,args.only)
