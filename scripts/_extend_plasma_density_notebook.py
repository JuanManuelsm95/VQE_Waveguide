"""Append shared-density experiments to notebook 22 without removing existing cells."""
from pathlib import Path
import nbformat as nbf

def density_cells():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    return [md(r'''## Shared-density sweeps for both operators (added comparison)

Keep all preceding experiments, including the X-mode magnetic-field sweep. Here **both O and X operators** are evaluated over **both** peak-density intervals:

1. $0\leq N_0\leq10^{17}\,\mathrm{m}^{-3}$;
2. $0\leq N_0\leq9\times10^{18}\,\mathrm{m}^{-3}$.

The Gaussian widths and geometry are unchanged. X modes use fixed $B_0=0.1$ T. The O solver uses **nx=4, ny=3 (16 × 8)** and the X solver uses **nx=3, ny=3 (8 × 8)**, matching the paper configurations (both 4 × 4 in quick validation mode). O and X branches still have different polarizations and boundary conditions: their frequencies are not expected to coincide at equal density or in vacuum.

Each X point repeats the full nonlinear solve above its density-dependent R cutoff. An unavailable bracket is recorded, never replaced with a different frequency branch. Curves contain gaps for unavailable/ambiguous states. This does not exclude physical modes outside the solver's upper interval.

Only `RUN_DENSITY_VQE=True` runs the selected density VQE points. The earlier `RUN_VQE=False` keeps the magnetic-field and other earlier experiments classical. The O and X density spectra are exported as two separate figures, each retaining both density ranges.'''),code('''from types import FunctionType
from scripts.plasma_sweep_statevector import DenseOrdinarySweepVQA, AdjointXSweepVQA

DENSITY_LIMITS = [1e17, 9e18]
DENSITY_GRIDS = {'O': O_GRID, 'X': X_GRID}
RUN_DENSITY_VQE = True
DENSITY_LAYERS = 8  # Same HEA, deeper than the original paper runs for field accuracy.
DENSITY_O_OPTIONS = dict(max_attempts=5, maxiter=800, residual_tol=.05, overlap_tol=.01)
DENSITY_X_OPTIONS = dict(tol=1e-4, max_iter=30, maxiter_inner=600, n_restarts=3,
                        residual_tol=.01, overlap_tol=.001)
DENSITY_B0 = .1
DENSITY_FRACTIONS = np.linspace(0, 1, 5 if QUICK else 21)
DENSITY_VQE_FRACTIONS = [0., .5, 1.]
density_config = dict(parent_config=config, grids=DENSITY_GRIDS, B0=DENSITY_B0, layers=DENSITY_LAYERS,
    O_options=DENSITY_O_OPTIONS, X_options=DENSITY_X_OPTIONS,
    acceleration_sha256=hashlib.sha256((ROOT/'scripts/plasma_sweep_statevector.py').read_bytes()).hexdigest(),
    limits=DENSITY_LIMITS, fractions=DENSITY_FRACTIONS.tolist(),
    marker_fractions=DENSITY_VQE_FRACTIONS, tracking_threshold=MIN_TRACK_OVERLAP,
    implementation_version=2)
density_id = hashlib.sha256(json.dumps(density_config,sort_keys=True).encode()).hexdigest()[:12]
DOUT = OUT/'shared_density'/density_id
DOUT.mkdir(parents=True,exist_ok=True)
(DOUT/'metadata.json').write_text(json.dumps(density_config,indent=2))

def density_solver(kind, peak):
    common = dict(Lx=Lx, Ly=Ly, n_layers=DENSITY_LAYERS, extra_layers_per_mode=EXTRA_LAYERS,
                  Ne_func=gaussian(float(peak)))
    if kind == 'O':
        return DenseOrdinarySweepVQA(*DENSITY_GRIDS['O'], mode_type='TM', **common)
    return AdjointXSweepVQA(*DENSITY_GRIDS['X'], B0=DENSITY_B0, **common)

print('Density grids:', {k: tuple(2**n for n in grid) for k,grid in DENSITY_GRIDS.items()}, 'X B₀:',DENSITY_B0,'T')
print('Density outputs:', DOUT)
'''),md('''### Reference spectra and continuation diagnostics

Five candidate ranks are computed to follow three branches. One-to-one maximum-overlap matching follows fields from the previous available point. Below-threshold matches are flagged and excluded from curves and VQE targets; refine the parameter interval before interpreting them. After a gap, comparison is to the last available field and the table records the number of missing steps. Candidate-level failures are exported separately. Successful roots must pass the nonlinear residual check independently of the bisection stopping condition.'''),code('''def trace_density(kind, limit):
    values = DENSITY_FRACTIONS*limit
    rows, fields, failures = [], {}, []
    previous, last_point = {}, {}
    for i, peak in enumerate(values):
        solver = density_solver(kind, peak)
        candidates = []
        if kind == 'O':
            ev, vv = np.linalg.eigh(solver.M_dense)
            for rank,j in enumerate(np.flatnonzero(ev > 1)[:5]):
                lam, psi = ev[j], vv[:,j]
                candidates.append((rank,solver.c*np.sqrt(lam),psi,
                    float(np.linalg.norm(solver.M_dense@psi-lam*psi)/lam)))
        else:
            for rank in range(5):
                try:
                    w,psi,_ = solver.solve_xmode(rank,tol=1e-10,max_iter=100,verbose=False)
                    residual=solver.solution_diagnostics(w,psi)['relative_residual']
                    if residual > 1e-6 or w <= solver.r_cutoff():
                        raise RuntimeError(f'Invalid upper-interval root: residual={residual}')
                    candidates.append((rank,w,psi,residual))
                except RuntimeError as exc:
                    failures.append(dict(kind=kind,limit=limit,point=i,density=peak,rank=rank,reason=str(exc)))
        matches = {}
        if i == 0:
            for j,c in enumerate(candidates):
                if c[0] < N_MODES: matches[c[0]]=(j,1.)
        elif candidates and previous:
            branches=sorted(previous)
            score=abs(np.column_stack([previous[b] for b in branches]).conj().T @
                      np.column_stack([c[2] for c in candidates]))**2
            rr,cc=linear_sum_assignment(-score)
            matches={branches[r]:(int(c),float(score[r,c])) for r,c in zip(rr,cc)}
        for branch in range(N_MODES):
            row=dict(kind=kind,limit=limit,point=i,parameter=float(peak),branch=branch,
                     R_GHz=np.nan if kind=='O' else solver.r_cutoff()/(2*np.pi*1e9))
            if branch not in matches:
                row.update(status='unavailable',rank=np.nan,f_GHz=np.nan,omega=np.nan,
                    tracking_overlap=np.nan,relative_residual=np.nan,gap_steps=np.nan)
            else:
                j,overlap=matches[branch]
                rank,w,psi,residual=candidates[j]
                ok=overlap >= MIN_TRACK_OVERLAP
                row.update(status='available' if ok else 'ambiguous',rank=rank,
                    f_GHz=w/(2*np.pi*1e9),omega=w,tracking_overlap=overlap,
                    relative_residual=residual,gap_steps=i-last_point.get(branch,i)-1 if i else 0)
                if ok:
                    psi=phase_align(psi,previous.get(branch))
                    fields[i,branch]=psi
                    previous[branch]=psi
                    last_point[branch]=i
            rows.append(row)
    frame=pd.DataFrame(rows)
    return frame,fields,failures

density_refs, density_fields, density_failures = {}, {}, []
for limit in DENSITY_LIMITS:
    for kind in ['O','X']:
        frame,fields,failures=trace_density(kind,limit)
        density_refs[kind,limit]=frame
        density_fields[kind,limit]=fields
        density_failures.extend(failures)
        stem=f'{kind}_Nmax_{limit:.0e}'
        frame.to_csv(DOUT/(stem+'_classical.csv'),index=False)
        np.savez_compressed(DOUT/(stem+'_fields.npz'),
            **{f'p{i}_b{k}':v for (i,k),v in fields.items()})
        print(stem, frame.status.value_counts().to_dict())
        valid=frame[frame.status=='available']
        assert (valid.relative_residual < 1e-6).all()
        if kind=='X': assert (valid.f_GHz > valid.R_GHz).all()
pd.DataFrame(density_failures,columns=['kind','limit','point','density','rank','reason']).to_csv(
    DOUT/'classical_candidate_failures.csv',index=False)
density_all=pd.concat(density_refs.values(),ignore_index=True)
display(density_all[density_all.status!='available'])
'''),md('''### Selected VQE density points

At 0%, 50%, and 100% of each density interval, run the validated solver workflow. These runs use 8+k HEA layers and exact dense statevector/adjoint gradients, with the same physical operators and acceptance checks. This simulator acceleration is not a quantum resource claim. The helper's operator factories and output directory are bound locally, leaving the original magnetic-field experiment unchanged. O modes retain sequential deflation and failures block higher ranks. The X routine repeats its frequency search. Classical tracking gaps are reported as skipped targets, rather than silently relabeling another mode. Duplicate physical endpoints in the two intervals have separate, fully identified checkpoints. Failed targets receive one additional pass with 12+k layers and larger budgets; the original attempts are preserved and the final table records both the initial status and the actual base depth. Thresholds are unchanged.'''),code('''density_vqe_records=[]
if RUN_DENSITY_VQE:
    for limit in DENSITY_LIMITS:
        for kind in ['O','X']:
            frame=density_refs[kind,limit]
            fields=density_fields[kind,limit]
            subdir=DOUT/f'{kind}_Nmax_{limit:.0e}'
            subdir.mkdir(exist_ok=True)
            context=dict(run_markers.__globals__)
            context.update(OUT=subdir,O_OPTIONS=DENSITY_O_OPTIONS,X_OPTIONS=DENSITY_X_OPTIONS,ordinary=lambda peak: density_solver('O',peak),
                           extraordinary=lambda peak: density_solver('X',peak))
            bound_runner=FunctionType(run_markers.__code__,context,run_markers.__name__)
            values=DENSITY_FRACTIONS*limit
            for fraction in DENSITY_VQE_FRACTIONS:
                i=int(np.argmin(abs(DENSITY_FRACTIONS-fraction)))
                valid=frame[(frame.point==i)&(frame.status=='available')]
                missing=frame[(frame.point==i)&(frame.status!='available')]
                for _,r in missing.iterrows():
                    density_vqe_records.append(dict(kind=kind,limit=limit,point=i,
                        parameter=float(values[i]),branch=int(r.branch),status='skipped',
                        reason='Classical branch unavailable or ambiguous'))
                if valid.empty: continue
                recs=bound_runner(kind,values,[float(values[i])],valid,fields)
                for rec in recs:
                    rec=dict(rec,limit=limit)
                    density_vqe_records.append(rec)
else:
    print('Density VQE markers not run: RUN_DENSITY_VQE=False.')
# Second pass only for failed targets; original attempt files remain untouched.
DENSITY_RETRY_LAYERS = 12
retry_O_options = dict(DENSITY_O_OPTIONS, max_attempts=8, maxiter=1800)
retry_X_options = dict(DENSITY_X_OPTIONS, maxiter_inner=1400, n_restarts=4)
retry_config = dict(layers=DENSITY_RETRY_LAYERS, O_options=retry_O_options,
                    X_options=retry_X_options, seed_offset=500000)
retry_id = hashlib.sha256(json.dumps(retry_config,sort_keys=True).encode()).hexdigest()[:12]
retry_root = DOUT/('retries_'+retry_id)
for rec in density_vqe_records:
    rec['layers_base']=DENSITY_LAYERS
if RUN_DENSITY_VQE:
    retry_root.mkdir(exist_ok=True)
    (retry_root/'metadata.json').write_text(json.dumps(retry_config,indent=2))
    groups=sorted({(r['kind'],r['limit'],r['point']) for r in density_vqe_records
        if r['status'] in ('failed','wrong_or_mixed_mode') and r.get('branch') is not None})
    def retry_solver(kind,peak):
        solver=density_solver(kind,peak)
        solver.n_layers=DENSITY_RETRY_LAYERS
        return solver
    for kind,limit,i in groups:
        frame=density_refs[kind,limit]
        valid=frame[(frame.point==i)&(frame.status=='available')]
        if kind=='X':
            failed_ranks={r['rank'] for r in density_vqe_records
                if r['kind']==kind and r['limit']==limit and r['point']==i
                and r['status'] in ('failed','wrong_or_mixed_mode')}
            valid=valid[valid['rank'].isin(failed_ranks)]
        if valid.empty: continue
        subdir=retry_root/f'{kind}_Nmax_{limit:.0e}'
        subdir.mkdir(exist_ok=True)
        context=dict(run_markers.__globals__)
        context.update(OUT=subdir,SEED=SEED+500000,O_OPTIONS=retry_O_options,X_OPTIONS=retry_X_options,
            ordinary=lambda peak: retry_solver('O',peak),
            extraordinary=lambda peak: retry_solver('X',peak))
        runner=FunctionType(run_markers.__code__,context,run_markers.__name__)
        values=DENSITY_FRACTIONS*limit
        print(f'Retrying {kind}, density={values[i]:.3g}, base layers={DENSITY_RETRY_LAYERS}',flush=True)
        retried=runner(kind,values,[float(values[i])],valid,density_fields[kind,limit])
        for rec in retried:
            for j,old in enumerate(density_vqe_records):
                if (old['kind'],old['limit'],old['point'],old.get('rank'))==(kind,limit,i,rec['rank']):
                    density_vqe_records[j]=dict(rec,limit=limit,layers_base=DENSITY_RETRY_LAYERS,
                                               initial_status=old['status'])
                    break

density_vqe=pd.DataFrame(density_vqe_records).reindex(columns=[
    'kind','limit','point','parameter','branch','rank','status','f_GHz',
    'frequency_error_pct','field_residual_pct','squared_overlap','reason','layers_base','initial_status'])
if len(density_vqe):
    density_vqe.to_csv(DOUT/'vqe_diagnostics.csv',index=False)
    display(density_vqe)
'''),md('''### Targeted O-mode retry and X modes near the R cutoff

The missing O-mode 2 point at $N_0=9\\times10^{18}$ m⁻³ is retried with fresh seeds until it passes both the original residual test and the reference-mode identification check. Previously accepted variational modes 0 and 1 are kept for deflation. Every attempt is saved.

One additional X-mode density is chosen for each branch from the classical sweep, near an 8% relative frequency gap $(f-f_R)/f$. The selected densities are recorded below. These are full self-consistent VQE runs, not fixed-frequency evaluations at a classical root. They reuse accepted **vacuum VQE parameters**, extended by identity-equivalent zero-angle layers, and use 24+k layers initially (32+k on a failed retry). The lower bracket starts 4% above the R cutoff and moves closer only when its observed sign requires it; the upper sign and final nonlinear residual are still checked. This avoids deliberately starting at the nearly singular $1+10^{-6}$ cutoff offset.

Successful targeted results update the markers; failed attempts stay in the diagnostics. These are selected successful runs, not seed-averaged performance or success-rate estimates. Original checkpoints and the magnetic-field experiment remain intact.'''),code('''from scripts.refine_density_vqe import run_refinement

RUN_TARGETED_REFINEMENT = True
if RUN_DENSITY_VQE and RUN_TARGETED_REFINEMENT and not QUICK:
    targeted_records=run_refinement(DOUT)
    for record in targeted_records:
        matching=(density_vqe.kind==record['kind']) & (density_vqe.branch==record['branch']) & np.isclose(
            density_vqe.parameter.astype(float),record['parameter'],rtol=1e-12,atol=0)
        density_vqe=density_vqe.loc[~matching]
        simple={key:value for key,value in record.items()
                if key not in ['diagnostics','frozen_history','target','bracket_margins']}
        density_vqe=pd.concat([density_vqe,pd.DataFrame([simple])],ignore_index=True)
    density_vqe.to_csv(DOUT/'vqe_diagnostics_with_refinement.csv',index=False)
    display(pd.DataFrame([{key:r.get(key) for key in ['kind','branch','parameter','status',
        'f_GHz','frequency_error_pct','field_residual_pct','squared_overlap','layers_base','attempt']}
        for r in targeted_records]))
else:
    print('Targeted refinement disabled or quick validation mode.')
'''),md('''### Separate O-mode and X-mode density figures

Each of the two figures contains both density ranges. Circles show accepted VQE points; the number of failed/skipped target attempts is printed. VQE markers appear in these density figures and their standalone paper exports. The additional shift figure remains classical. Absolute frequencies show the different vacuum cutoffs; frequency shifts relative to each branch's own vacuum value isolate plasma loading. The dashed X line is the sampled R cutoff. Missing curve segments indicate unavailable or ambiguous tracked solutions. These are fixed-grid results, not a continuum convergence claim.'''),code('''def density_save(fig,name):
    main = name in ['O_density_sweep_vqe','X_density_sweep_vqe']
    bbox = None if main else 'tight'
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    fig.savefig(DOUT/(name+'.png'),dpi=180,bbox_inches=bbox)
    fig.savefig(DOUT/(name+'.pdf'),bbox_inches=bbox)
    if main:
        from IPython.display import Image
        display(Image(filename=str(DOUT/(name+'.png'))))
        plt.close(fig)
    else:
        plt.show()

for kind in ['O','X']:
    fig,axes=plt.subplots(1,2,figsize=(12,5.2))
    fig.subplots_adjust(left=.09,right=.98,bottom=.25,top=.80,wspace=.25)
    for ax,limit in zip(axes,DENSITY_LIMITS):
        scale=1e17 if limit==1e17 else 1e18
        frame=density_refs[kind,limit]
        for branch in range(N_MODES):
            sub=frame[frame.branch==branch].sort_values('point')
            ax.plot(sub.parameter/scale,sub.f_GHz.where(sub.status=='available'),
                    color=f'C{branch}',label=f'Mode {branch}: classical')
            if len(density_vqe):
                pts=density_vqe[(density_vqe.kind==kind)&(density_vqe.limit==limit)&
                    (density_vqe.branch==branch)&(density_vqe.status=='accepted')]
                ax.scatter(pts.parameter/scale,pts.f_GHz,color=f'C{branch}',
                    facecolors='none',marker='o',s=65,linewidths=1.5,zorder=4,
                    label=f'Mode {branch}: VQE' if len(pts) else None)
        if kind=='X':
            sub=frame[frame.branch==0]
            ax.plot(sub.parameter/scale,sub.R_GHz,'k--',label='R cutoff')
        ax.set(title=f'Peak density up to {limit:.0e} m⁻³',
            xlabel=f'Peak electron density N₀ ({scale:.0e} m⁻³)',ylabel='Cutoff frequency (GHz)')
        ax.grid(alpha=.25)
    grid=DENSITY_GRIDS[kind]
    fig.suptitle(f'{kind} modes: {2**grid[0]} × {2**grid[1]} grid'+(' ; B₀ = 0.1 T' if kind=='X' else ''))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.11),ncol=3 if kind=='O' else 4,fontsize=9)
    density_save(fig,kind+'_density_sweep_vqe')

# Preserve the earlier frequency-shift comparison, without additional VQE markers.
fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
for col,limit in enumerate(DENSITY_LIMITS):
    scale=1e17 if limit==1e17 else 1e18
    for row,kind in enumerate(['O','X']):
        ax=axes[row,col]; frame=density_refs[kind,limit]
        for branch in range(N_MODES):
            sub=frame[frame.branch==branch].sort_values('point')
            ax.plot(sub.parameter/scale,sub.f_GHz.where(sub.status=='available')-sub.f_GHz.iloc[0],
                    color=f'C{branch}',label=f'Mode {branch}')
        ax.set(title=f'{kind}: N₀ ≤ {limit:.0e} m⁻³',
            xlabel=f'Peak electron density N₀ ({scale:.0e} m⁻³)',ylabel='f(N₀) − f(0) (GHz)')
        ax.grid(alpha=.25); ax.legend(fontsize=8)
density_save(fig,'shared_density_shifts')
if len(density_vqe):
    print('Density VQE statuses:')
    display(density_vqe.groupby(['kind','limit','status']).size().rename('count').reset_index())

endpoints=density_all[density_all.point==len(DENSITY_FRACTIONS)-1]
display(endpoints[['kind','limit','branch','rank','f_GHz','R_GHz','relative_residual','status']])
'''),md('''### Paper figures: high-density sweeps

Standalone O and X figures for peak densities up to $9\times10^{18}$ m$^{-3}$, using the same classical curves and accepted VQE results (including the targeted reruns). Each figure has its own editable code cell below. Change TITLE, axis labels, limits, colors, and export settings at the top of the desired cell; rerunning it only redraws and exports that figure using the loaded results. No additional optimization is required. PDF and SVG are vector exports; PNG is saved at 600 dpi. Original two-range figures are retained.'''),code('''# O-mode paper figure: edit these settings and rerun this cell only.
from matplotlib.backends.backend_agg import FigureCanvasAgg
from IPython.display import Image

kind = 'O'
TITLE = 'O mode: 16 × 8 grid'  # Use '' for no title.
XLABEL = r'Peak electron density $N_0$ ($10^{18}$ m$^{-3}$)'
YLABEL = 'Cutoff frequency (GHz)'
FIGSIZE = (6.4, 4.8)
XLIM = (-0.2, 9.2)
YLIM = None  # Automatic; or set (minimum, maximum).
COLORS = ['C0', 'C1', 'C2']
LINE_WIDTH = 1.6
MARKER_SIZE = 48
LEGEND_COLUMNS = 3
PNG_DPI = 600
OUTPUT_NAME = 'O_density_sweep_high_density_paper'

with plt.rc_context({'font.size':10, 'axes.labelsize':11, 'axes.titlesize':11,
                     'legend.fontsize':8, 'pdf.fonttype':42, 'ps.fonttype':42}):
    fig,ax=plt.subplots(figsize=FIGSIZE)
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=.13,right=.97,bottom=.29,top=.91)
    frame=density_refs[kind,9e18]
    for branch in range(N_MODES):
        sub=frame[frame.branch==branch].sort_values('point')
        ax.plot(sub.parameter/1e18,sub.f_GHz.where(sub.status=='available'),
                color=COLORS[branch],lw=LINE_WIDTH,label=f'Mode {branch}: classical')
        if len(density_vqe):
            pts=density_vqe[(density_vqe.kind==kind)&(density_vqe.limit==9e18)&
                (density_vqe.branch==branch)&(density_vqe.status=='accepted')]
            ax.scatter(pts.parameter/1e18,pts.f_GHz,edgecolors=COLORS[branch],
                facecolors='none',s=MARKER_SIZE,linewidths=1.4,zorder=4,
                label=f'Mode {branch}: VQE' if len(pts) else None)
    if kind=='X':
        sub=frame[frame.branch==0].sort_values('point')
        ax.plot(sub.parameter/1e18,sub.R_GHz,'k--',lw=1.5,label='R cutoff')
    grid=DENSITY_GRIDS[kind]
    ax.set(xlabel=XLABEL, ylabel=YLABEL, xlim=XLIM, ylim=YLIM, title=TITLE)
    ax.set_xticks(np.arange(0,10,1))
    ax.grid(alpha=.2,lw=.6)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.53,.015),
               ncol=LEGEND_COLUMNS,frameon=False,columnspacing=1.4,handlelength=2.2)
    name=OUTPUT_NAME
    fig.savefig(DOUT/(name+'.png'),dpi=PNG_DPI)
    fig.savefig(DOUT/(name+'.pdf'))
    fig.savefig(DOUT/(name+'.svg'))
    display(Image(filename=str(DOUT/(name+'.png')),width=768))
    plt.close(fig)
    print('Paper figure:',DOUT/(name+'.pdf'))
'''),md('''### X-mode paper figure

Edit the settings at the top of this cell independently of the O-mode figure.'''),code('''# X-mode paper figure: edit these settings and rerun this cell only.
from matplotlib.backends.backend_agg import FigureCanvasAgg
from IPython.display import Image

kind = 'X'
TITLE = 'X mode: 8 × 8 grid; $B_0=0.1$ T'  # Use '' for no title.
XLABEL = r'Peak electron density $N_0$ ($10^{18}$ m$^{-3}$)'
YLABEL = 'Cutoff frequency (GHz)'
FIGSIZE = (6.4, 4.8)
XLIM = (-0.2, 9.2)
YLIM = None  # Automatic; or set (minimum, maximum).
COLORS = ['C0', 'C1', 'C2']
LINE_WIDTH = 1.6
MARKER_SIZE = 48
LEGEND_COLUMNS = 3
PNG_DPI = 600
OUTPUT_NAME = 'X_density_sweep_high_density_paper'

with plt.rc_context({'font.size':10, 'axes.labelsize':11, 'axes.titlesize':11,
                     'legend.fontsize':8, 'pdf.fonttype':42, 'ps.fonttype':42}):
    fig,ax=plt.subplots(figsize=FIGSIZE)
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=.13,right=.97,bottom=.29,top=.91)
    frame=density_refs[kind,9e18]
    for branch in range(N_MODES):
        sub=frame[frame.branch==branch].sort_values('point')
        ax.plot(sub.parameter/1e18,sub.f_GHz.where(sub.status=='available'),
                color=COLORS[branch],lw=LINE_WIDTH,label=f'Mode {branch}: classical')
        if len(density_vqe):
            pts=density_vqe[(density_vqe.kind==kind)&(density_vqe.limit==9e18)&
                (density_vqe.branch==branch)&(density_vqe.status=='accepted')]
            ax.scatter(pts.parameter/1e18,pts.f_GHz,edgecolors=COLORS[branch],
                facecolors='none',s=MARKER_SIZE,linewidths=1.4,zorder=4,
                label=f'Mode {branch}: VQE' if len(pts) else None)
    if kind=='X':
        sub=frame[frame.branch==0].sort_values('point')
        ax.plot(sub.parameter/1e18,sub.R_GHz,'k--',lw=1.5,label='R cutoff')
    grid=DENSITY_GRIDS[kind]
    ax.set(xlabel=XLABEL, ylabel=YLABEL, xlim=XLIM, ylim=YLIM, title=TITLE)
    ax.set_xticks(np.arange(0,10,1))
    ax.grid(alpha=.2,lw=.6)
    handles,labels=ax.get_legend_handles_labels()
    r_index = labels.index('R cutoff')
    mode_indices = [i for i in range(len(labels)) if i != r_index]
    fig.legend([handles[i] for i in mode_indices],
               [labels[i] for i in mode_indices],
               loc='lower center',bbox_to_anchor=(.53,.065),
               ncol=LEGEND_COLUMNS,frameon=False,columnspacing=1.4,handlelength=2.2)
    # Separate final row, centered underneath the mode entries.
    fig.legend([handles[r_index]],[labels[r_index]],
               loc='lower center',bbox_to_anchor=(.53,.005),
               frameon=False,handlelength=2.2)
    name=OUTPUT_NAME
    fig.savefig(DOUT/(name+'.png'),dpi=PNG_DPI)
    fig.savefig(DOUT/(name+'.pdf'))
    fig.savefig(DOUT/(name+'.svg'))
    display(Image(filename=str(DOUT/(name+'.png')),width=768))
    plt.close(fig)
    print('Paper figure:',DOUT/(name+'.pdf'))
'''),md('''### Fields at both shared-density endpoints

Columns show O and X at each of the two peak densities, on their respective paper grids. Magnitudes share a scale across each complete figure; X phases use the continuation phase convention and are masked below 5% of peak amplitude. These are classical reference fields; the earlier VQE diagnostics determine whether variational fields reproduce them. Comparing O $E_z$ with X $H_z$ describes different scalar mode structures, not equal physical field amplitudes.'''),code('''i=len(DENSITY_FRACTIONS)-1
panels=[('O',DENSITY_LIMITS[0]),('X',DENSITY_LIMITS[0]),
        ('O',DENSITY_LIMITS[1]),('X',DENSITY_LIMITS[1])]
amplitudes=[abs(v).max() for key in panels for (p,k),v in density_fields[key].items() if p==i]
vmax=max(amplitudes,default=1.)
fig,axes=plt.subplots(N_MODES,4,figsize=(14,8),constrained_layout=True,squeeze=False)
for col,key in enumerate(panels):
    kind,limit=key
    for k in range(N_MODES):
        ax=axes[k,col]; psi=density_fields[key].get((i,k))
        if psi is None:
            ax.text(.5,.5,'Unavailable / ambiguous',ha='center',transform=ax.transAxes)
        else:
            im=ax.imshow(abs(psi).reshape(2**DENSITY_GRIDS[kind][1],2**DENSITY_GRIDS[kind][0]),
                origin='lower',extent=extent,cmap='viridis',vmin=0,vmax=vmax)
        ax.set(title=f'{kind}, N₀={limit:.0e}, branch {k}',xlabel='x (mm)',ylabel='y (mm)')
if amplitudes: fig.colorbar(im,ax=axes.ravel().tolist(),label='Normalized grid magnitude')
density_save(fig,'shared_density_endpoint_fields')

fig,axes=plt.subplots(N_MODES,2,figsize=(9,8),constrained_layout=True,squeeze=False)
phase_image=None
for col,limit in enumerate(DENSITY_LIMITS):
    for k in range(N_MODES):
        ax=axes[k,col]; psi=density_fields['X',limit].get((i,k))
        if psi is None:
            ax.text(.5,.5,'Unavailable / ambiguous',ha='center',transform=ax.transAxes)
        else:
            z=psi.reshape(2**DENSITY_GRIDS['X'][1],2**DENSITY_GRIDS['X'][0])
            phase=np.ma.masked_where(abs(z)<.05*abs(z).max(),np.angle(z))
            phase_image=ax.imshow(phase,origin='lower',extent=extent,cmap='twilight',vmin=-np.pi,vmax=np.pi)
        ax.set(title=f'X, N₀={limit:.0e}, branch {k}',xlabel='x (mm)',ylabel='y (mm)')
if phase_image is not None:
    fig.colorbar(phase_image,ax=axes.ravel().tolist(),label='H_z phase (rad)')
density_save(fig,'shared_density_X_endpoint_phase')
print('Original experiments preserved. Added density outputs:',DOUT)
''')]

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    path=root/'notebooks/04_plasma_parameter_sweeps.ipynb'
    nb=nbf.read(path,as_version=4)
    title='## Shared-density sweeps for both operators (added comparison)'
    if any(c.cell_type=='markdown' and c.source.startswith(title) for c in nb.cells):
        raise RuntimeError('Density section already exists; refusing to overwrite notebook edits.')
    nb.cells.extend(density_cells())
    nbf.validate(nb); nbf.write(nb,path)
    generator=root/'scripts/_gen_plasma_sweeps_notebook.py'
    s=generator.read_text()
    anchor='nb=nbf.v4.new_notebook(cells=cells,'
    addition='from _extend_plasma_density_notebook import density_cells\ncells.extend(density_cells())\n'
    if addition not in s:
        if anchor not in s: raise RuntimeError('Generator insertion point not found')
        generator.write_text(s.replace(anchor,addition+anchor,1))
    print('Appended',len(density_cells()),'cells; retained all original cells and outputs.')


