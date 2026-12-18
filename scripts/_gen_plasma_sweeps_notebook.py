"""Generate notebook 04: physical parameter sweeps at fixed spatial resolution.

The notebook was numbered 22 when its runs were recorded, which is why its
results directory is still results/22_plasma_parameter_sweeps/.

This writes the notebook from scratch, without outputs. The executed notebook
also has later manual edits to its paper-figure cells, so the script refuses to
overwrite an existing notebook unless given --force.
"""
import sys
from pathlib import Path
import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []
def M(s): cells.append(md(s))
def C(s): cells.append(code(s))
M(r'''# 04 — Plasma parameter sweeps: ordinary and extraordinary cutoff modes

This notebook asks how plasma loading and magnetization change the first three cutoff modes of a 15 × 10 mm PEC waveguide. Geometry, grid and Gaussian widths stay fixed.

* **O modes:** vary peak density from vacuum to $9\times10^{18}\,\mathrm{m}^{-3}$ on the paper's 16 × 8 grid.
* **X modes:** vary $B_0$ from 0 to 0.2 T at peak density $10^{17}\,\mathrm{m}^{-3}$ on the paper's 8 × 8 grid. Every point requires a new nonlinear frequency solve above the R cutoff.
* Dense classical curves provide the discrete reference; selected VQE points test the variational calculation. Fields are normalized grid coefficients, not absolute electromagnetic amplitudes.

This is a physical-parameter study, not a qubit-scaling or optimizer benchmark. All VQE calculations are noiseless statevector simulations. Classical X-mode lower states are used for deflation by the existing solver. Neither discrete agreement nor small residuals establish continuum convergence or quantum advantage.

**Run:** use the repository's WSL `.venv` kernel. Earlier experiments keep `RUN_VQE=False`. The final density section uses its own `RUN_DENSITY_VQE=True` switch and produces the two separate O/X figures with VQE markers. Set both switches to `False` for a classical-only preview. Density VQE can take several minutes; attempts, failures, and deeper retries are checkpointed, and reruns reuse matching cached results.''')
C('''from pathlib import Path
import sys, os, json, hashlib, platform, importlib.metadata
from datetime import datetime, timezone
import numpy as np
import pandas as pd  # Install if needed: %pip install pandas
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from IPython.display import display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src/coldplasma_vqe_waveguide.py').exists())
sys.path.insert(0, str(ROOT))
from src.coldplasma_vqe_waveguide import WaveguideModeVQA
from src.xmode_tensor_vqe_waveguide import XModeTensorVQA

RUN_VQE = False  # Earlier experiments stay classical; density uses RUN_DENSITY_VQE.
RETRY_FAILED = False  # Set True after increasing budgets to retry failed points.
QUICK = os.environ.get('PLASMA_SWEEP_QUICK', '0') == '1'  # validation only
Lx, Ly = 0.015, 0.010
N0_O, N0_X = 9e18, 1e17
O_GRID, X_GRID = ((2, 2), (2, 2)) if QUICK else ((4, 3), (3, 3))
N_MODES = 3
ALPHAS = np.linspace(0, 1, 5 if QUICK else 21)
BFIELDS = np.linspace(0, .2, 5 if QUICK else 21)
O_MARKERS = [0., .5, 1.]
X_MARKERS = [0., .1, .2]
LAYERS, EXTRA_LAYERS, SEED = 4, 1, 22000
O_OPTIONS = dict(max_attempts=5, maxiter=500, residual_tol=.05, overlap_tol=.01)
X_OPTIONS = dict(tol=1e-4, max_iter=30, maxiter_inner=400, n_restarts=3,
                 residual_tol=.01, overlap_tol=.001)
MIN_TRACK_OVERLAP = .8  # squared overlap; flag ambiguous tracking
MIN_TARGET_OVERLAP = .95  # reference check, separate from solver acceptance

source_hashes = {name: hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()
                for name in ['coldplasma_vqe_waveguide.py', 'xmode_tensor_vqe_waveguide.py',
                             'pinn_warmstart_vqe.py']}
config = dict(Lx=Lx, Ly=Ly, N0_O=N0_O, N0_X=N0_X, O_GRID=O_GRID, X_GRID=X_GRID,
              alphas=ALPHAS.tolist(), Bfields=BFIELDS.tolist(), O_markers=O_MARKERS,
              X_markers=X_MARKERS, layers=LAYERS, extra_layers=EXTRA_LAYERS,
              O_options=O_OPTIONS, X_options=X_OPTIONS, seed=SEED, n_modes=N_MODES,
              min_target_overlap=MIN_TARGET_OVERLAP, source_hashes=source_hashes)
run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
OUT = ROOT/'results'/'22_plasma_parameter_sweeps'/run_id
OUT.mkdir(parents=True, exist_ok=True)
def package_version_or_none(name):
    # Provenance is optional: missing distribution metadata must not stop a run.
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

metadata = dict(config=config, created_utc=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(), packages={p: package_version_or_none(p)
                for p in ['numpy', 'scipy', 'qiskit', 'nbformat']})
if not (OUT/'metadata.json').exists():
    (OUT/'metadata.json').write_text(json.dumps(metadata, indent=2))
print('Output:', OUT, '\\nVQE enabled:', RUN_VQE, '\\nQuick validation grids:', QUICK)

def gaussian(peak):
    return lambda x, y: peak*np.exp(-.5*((x-Lx/2)/(Lx/4))**2-.5*((y-Ly/2)/(Ly/4))**2)

def ordinary(alpha):
    return WaveguideModeVQA(*O_GRID, n_layers=LAYERS, mode_type='TM', Lx=Lx, Ly=Ly,
        Ne_func=gaussian(alpha*N0_O), extra_layers_per_mode=EXTRA_LAYERS)

def extraordinary(B):
    return XModeTensorVQA(*X_GRID, Lx=Lx, Ly=Ly, B0=B, Ne_func=gaussian(N0_X),
        n_layers=LAYERS, extra_layers_per_mode=EXTRA_LAYERS)

def phase_align(v, reference=None):
    v = np.array(v, dtype=complex, copy=True)
    z = v[np.argmax(abs(v))] if reference is None else np.vdot(reference, v)
    return v*np.exp(-1j*np.angle(z))

def savefig(fig, name):
    fig.savefig(OUT/(name+'.png'), dpi=180, bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'), bbox_inches='tight')
    plt.show()
''')
M(r'''## Classical reference and mode identity

Solve the lowest **five candidate modes** at each parameter value, then follow three branches by maximum squared field overlap with the previous point using one-to-one assignment. The extra candidates allow a tracked branch to leave the lowest three. Rank and overlap are retained. Low overlaps are flagged; near degeneracies, reduce the step and consider subspace tracking before interpreting an individual mode.

For X modes, candidate fields belong to their own self-consistent frequencies. Their overlaps are a continuation heuristic, not an orthogonality assertion for a single fixed matrix. A missing bracket is recorded as unavailable on this restricted interval, not as proof that no physical mode exists elsewhere.''')
C('''def trace_classical(kind, values):
    rows, fields, previous = [], {}, None
    for i, value in enumerate(values):
        solver = ordinary(value) if kind == 'O' else extraordinary(value)
        candidates = []
        if kind == 'O':
            eigs, vecs = np.linalg.eigh(solver.M_dense)
            keep = np.flatnonzero(eigs > 1)[:5]
            for rank, j in enumerate(keep):
                psi, lam = vecs[:, j], eigs[j]
                candidates.append((rank, solver.c*np.sqrt(lam), psi,
                    np.linalg.norm(solver.M_dense@psi-lam*psi)/lam))
        else:
            for rank in range(5):
                try:
                    w, psi, _ = solver.solve_xmode(rank, tol=1e-10, max_iter=100, verbose=False)
                    residual = solver.solution_diagnostics(w, psi)['relative_residual']
                    if residual > 1e-6:
                        raise RuntimeError(f'Classical residual too large: {residual}')
                    candidates.append((rank, w, psi, residual))
                except RuntimeError as exc:
                    print(f'X B={value:.3f}, rank={rank}: {exc}')
        if len(candidates) < N_MODES:
            raise RuntimeError(f'{kind} at {value}: insufficient accessible candidates; narrow the sweep.')
        vectors = np.column_stack([c[2] for c in candidates])
        if previous is None:
            selected, overlaps = np.arange(N_MODES), np.ones(N_MODES)
        else:
            score = abs(previous.conj().T@vectors)**2
            rr, cc = linear_sum_assignment(-score)
            selected = cc[np.argsort(rr)]
            overlaps = score[np.arange(N_MODES), selected]
        current = []
        for branch, j in enumerate(selected):
            rank, w, psi, residual = candidates[j]
            psi = phase_align(psi, None if previous is None else previous[:, branch])
            current.append(psi)
            fields[i, branch] = psi
            rows.append(dict(kind=kind, point=i, parameter=float(value), branch=branch,
                rank=rank, f_GHz=w/(2*np.pi*1e9), omega=w,
                relative_residual=residual, tracking_overlap=float(overlaps[branch]),
                tracking_ok=bool(overlaps[branch] >= MIN_TRACK_OVERLAP),
                R_GHz=np.nan if kind == 'O' else solver.r_cutoff()/(2*np.pi*1e9)))
        previous = np.column_stack(current)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/(kind+'_classical.csv'), index=False)
    np.savez_compressed(OUT/(kind+'_classical_fields.npz'),
                        **{f'p{i}_b{k}': v for (i,k),v in fields.items()})
    return frame, fields

oc, ofields = trace_classical('O', ALPHAS)
xc, xfields = trace_classical('X', BFIELDS)
for name, frame in [('O',oc), ('X',xc)]:
    print(name, 'minimum adjacent squared overlap:', frame.tracking_overlap.min())
    display(frame.loc[~frame.tracking_ok])
assert oc.relative_residual.max() < 1e-8
assert xc.relative_residual.max() < 1e-6
assert (xc.f_GHz > xc.R_GHz).all()
''')
M(r'''## Selected VQE points and independent validation

Set `RUN_VQE=True` above and rerun to add markers. Each point uses a fresh solver and fixed seeds. O modes are solved in rank order using previously accepted variational states; if a lower mode fails validation or targets the wrong reference mode, higher modes at that point are skipped. X modes repeat the complete frequency search and use the solver's classical lower-mode deflation.

Only solutions passing both solver checks and a squared overlap of at least 0.95 with the intended classical mode appear as accepted markers. Failures remain in the diagnostic table and checkpoints. Frequency errors, field residuals and overlaps are separate quantities. Cache files include parameters and states for accepted results; failed solver diagnostics are retained when available. Budget changes generate a new output directory.''')
C('''def json_default(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    raise TypeError(type(x).__name__)

def run_markers(kind, values, markers, frame, fields):
    records = []
    for marker in markers:
        i = int(np.argmin(abs(values-marker)))
        if not np.isclose(values[i], marker): raise ValueError('Marker must lie on the reference grid.')
        value = float(values[i])
        refs = frame[frame.point == i]
        solver = ordinary(value) if kind == 'O' else extraordinary(value)
        rank_to_branch = dict(zip(refs['rank'], refs.branch))
        blocked = False
        ranks = range(int(refs['rank'].max())+1) if kind == 'O' else sorted(int(rank) for rank in rank_to_branch)
        for rank in ranks:
            branch = rank_to_branch.get(rank)
            seed = SEED + (0 if kind == 'O' else 100000) + i*100 + rank
            base = OUT/f'{kind}_p{i}_rank{rank}'
            cache = base.with_suffix('.json')
            rec = None
            if cache.exists():
                stored = json.loads(cache.read_text())
                if stored['status'] == 'accepted' or not RETRY_FAILED:
                    rec = stored
                    if kind == 'O' and rec['status'] == 'accepted':
                        saved = np.load(base.with_suffix('.npz'))
                        solver.optimized_states.append(saved['psi'])
                        solver.optimized_circuits.append(solver.ansatz(saved['params'], rank))
                        solver.eigenvalues.append(rec['raw_energy'])
            if rec is None:
                rec = dict(kind=kind, point=i, parameter=value, branch=branch, rank=rank, seed=seed)
                if kind == 'O' and blocked:
                    rec.update(status='skipped', reason='Lower rank failed validation/identification')
                else:
                    print(f'{kind}: parameter={value:g}, rank={rank}', flush=True)
                    try:
                        if kind == 'O':
                            lam, params, history = solver.optimize_mode(rank, seed=seed, verbose=False, **O_OPTIONS)
                            psi = solver.optimized_states[-1]
                            w = solver.c*np.sqrt(lam)
                            diag = solver.last_optimization_diagnostics
                            residual = np.linalg.norm(solver.M_dense@psi-lam*psi)/lam
                        else:
                            w, psi, history, params = solver.solve_xmode_vqe(rank, seed=seed,
                                verbose=False, **X_OPTIONS)
                            diag = solver.last_xmode_diagnostics
                            lam, residual = diag['raw_energy'], diag['relative_residual']
                        # Verify even intervening ranks needed for O-mode deflation.
                        if kind == 'O':
                            ev, vv = np.linalg.eigh(solver.M_dense)
                            refpsi = vv[:, np.flatnonzero(ev > 1)[rank]]
                            refw = solver.c*np.sqrt(ev[np.flatnonzero(ev > 1)[rank]])
                        else:
                            refw, refpsi, _ = solver.solve_xmode(rank, tol=1e-10, verbose=False)
                        overlap = float(abs(np.vdot(refpsi, psi))**2)
                        rec.update(status='accepted' if overlap >= MIN_TARGET_OVERLAP else 'wrong_or_mixed_mode',
                            f_GHz=w/(2*np.pi*1e9), raw_energy=float(lam),
                            frequency_error_pct=100*abs(w-refw)/refw,
                            field_residual_pct=100*float(residual), squared_overlap=overlap,
                            diagnostics=diag)
                        np.savez_compressed(base.with_suffix('.npz'), psi=psi, params=params, history=history)
                    except RuntimeError as exc:
                        rec.update(status='failed', reason=str(exc), diagnostics=getattr(solver,
                            'last_optimization_diagnostics' if kind == 'O' else 'last_xmode_diagnostics', None))
                cache.write_text(json.dumps(rec, default=json_default, indent=2))
            if kind == 'O' and rec['status'] != 'accepted': blocked = True
            records.append(rec)
    return records

vqe_records = []
if RUN_VQE:
    vqe_records += run_markers('O', ALPHAS, O_MARKERS, oc, ofields)
    vqe_records += run_markers('X', BFIELDS, X_MARKERS, xc, xfields)
else:
    print('Classical preview only. Enable RUN_VQE for variational calculations; no VQE results are implied.')
vqe = pd.DataFrame(vqe_records).reindex(columns=['kind','point','parameter','branch','rank','seed','status','f_GHz','raw_energy','frequency_error_pct','field_residual_pct','squared_overlap','reason','diagnostics'])
if len(vqe):
    vqe.drop(columns=['diagnostics'], errors='ignore').to_csv(OUT/'vqe_diagnostics.csv', index=False)
    display(vqe.drop(columns=['diagnostics'], errors='ignore'))
''')
M('''## Spectra, mode separation, and the upper-interval boundary

Solid curves are classical discrete references, circles are accepted VQE points when enabled. The X-mode dashed line is the sampled-grid R cutoff, not a complete propagation diagram. The O and X panels have different densities and grids and should not be interpreted as a controlled polarization comparison. Consult tracking flags before assigning physical meaning to a branch.''')
C('''fig, axes = plt.subplots(1, 2, figsize=(12,4), constrained_layout=True)
for ax, kind, frame in [(axes[0], 'O', oc), (axes[1], 'X', xc)]:
    for branch in range(N_MODES):
        sub = frame[frame.branch == branch]
        x = sub.parameter*N0_O/1e18 if kind == 'O' else sub.parameter
        ax.plot(x, sub.f_GHz, color=f'C{branch}', label=f'Branch {branch} classical')
        if len(vqe):
            pts = vqe[(vqe.kind==kind)&(vqe.branch==branch)&(vqe.status=='accepted')]
            xp = pts.parameter*N0_O/1e18 if kind=='O' else pts.parameter
            ax.scatter(xp, pts.f_GHz, color=f'C{branch}', marker='o', s=55, facecolors='none',
                       label=f'Branch {branch} VQE')
    ax.set(ylabel='Cutoff frequency (GHz)', title=f'{kind} modes',
           xlabel=r'Peak density ($10^{18}$ m$^{-3}$)' if kind=='O' else 'Magnetic field B₀ (T)')
    ax.grid(alpha=.25)
    if kind=='X':
        sub = frame[frame.branch==0]
        ax.plot(sub.parameter, sub.R_GHz, 'k--', label='Sampled R cutoff')
    ax.legend(fontsize=8)
savefig(fig, 'frequency_sweeps')

fig, axes = plt.subplots(1,2,figsize=(12,3.5),constrained_layout=True)
for ax, frame, label in [(axes[0],oc,'Density multiplier α'),(axes[1],xc,'Magnetic field B₀ (T)')]:
    wide = frame.pivot(index='parameter', columns='branch', values='f_GHz')
    for k in [1,2]: ax.plot(wide.index, wide[k]-wide[k-1], label=f'f{k} − f{k-1}')
    ax.set(xlabel=label,ylabel='Tracked frequency difference (GHz)')
    ax.legend(); ax.grid(alpha=.25)
savefig(fig, 'mode_separations')

fig, ax = plt.subplots(figsize=(7,4),constrained_layout=True)
for branch in range(N_MODES):
    sub=xc[xc.branch==branch].sort_values('point')
    ax.plot(sub.parameter,1000*(sub.f_GHz-sub.f_GHz.iloc[0]),label=f'Branch {branch}')
ax.set(xlabel='Magnetic field B₀ (T)',ylabel='f(B) − f(0) (MHz)',
       title='X-mode magnetic shifts at fixed plasma density')
ax.legend(); ax.grid(alpha=.25)
savefig(fig,'extraordinary_frequency_shifts')

''')
M(r'''## O-mode density–field overlap

For $M(\alpha)=M(0)+\alpha V_0$ and a normalized nondegenerate classical eigenstate,
$ d\lambda_k/d\alpha=\langle\psi_k|V_0|\psi_k\rangle$.
Since $f_k^2=c^2\lambda_k/(4\pi^2)$, compare a finite-difference derivative of the tracked $f^2$ curve with the density-weighted overlap. The derivative comparison uses interior sweep points to avoid endpoint differencing errors. It is a diagnostic of the physical explanation, not a VQE convergence test. Degeneracies or tracking changes require separate interpretation.''')
C('''V0 = ordinary(1).M_dense-ordinary(0).M_dense
factor = ordinary(0).c**2/(4*np.pi**2*1e18)  # GHz² per eigenvalue
fig, axes = plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
overlap_rows = []
for branch in range(N_MODES):
    sub = oc[oc.branch==branch].sort_values('point')
    f2 = sub.f_GHz.to_numpy()**2
    expected = np.array([factor*np.vdot(ofields[i,branch], V0@ofields[i,branch]).real
                         for i in range(len(ALPHAS))])
    numerical = np.gradient(f2, ALPHAS, edge_order=2)
    axes[0].plot(ALPHAS, f2-f2[0], label=f'Branch {branch}')
    axes[1].plot(ALPHAS, expected, color=f'C{branch}',label=f'Overlap {branch}')
    axes[1].scatter(ALPHAS[1:-1],numerical[1:-1],color=f'C{branch}',s=12,marker='x')
    overlap_rows.extend(dict(alpha=float(a),branch=branch,overlap_slope=e,finite_difference_slope=d)
                        for a,e,d in zip(ALPHAS,expected,numerical))
axes[0].set(xlabel='Density multiplier α',ylabel='f²(α) − f²(0) (GHz²)')
axes[1].set(xlabel='Density multiplier α',ylabel='d(f²)/dα (GHz²)',title='Lines: overlap; crosses: finite differences')
for ax in axes: ax.legend(); ax.grid(alpha=.25)
savefig(fig,'ordinary_density_overlap')
pd.DataFrame(overlap_rows).to_csv(OUT/'ordinary_density_overlap.csv',index=False)
''')
M(r'''## Field redistribution at representative parameters

The following panels use **classical reference fields** to separate plasma physics from incomplete variational convergence. O-mode signed fields share one color scale. X-mode magnitude and phase are shown separately; global phase is aligned along the sweep, and phase is masked where the amplitude is below 5% of its maximum. This is the phase of $H_z$, not the full electric polarization. The density map shows the prescribed shape, whose widths do not change.''')
C('''extent = [0,Lx*1e3,0,Ly*1e3]
xx, yy = np.meshgrid(np.linspace(0,Lx,120),np.linspace(0,Ly,80))
fig, ax = plt.subplots(figsize=(5,3.5),constrained_layout=True)
im=ax.imshow(gaussian(1)(xx,yy),origin='lower',extent=extent,cmap='viridis',vmin=0,vmax=1)
ax.set(xlabel='x (mm)',ylabel='y (mm)',title='Gaussian density / peak density')
fig.colorbar(im,ax=ax); savefig(fig,'density_profile')

indices = [0,len(ALPHAS)//2,len(ALPHAS)-1]
vmax = max(abs(ofields[i,k]).max() for i in indices for k in range(N_MODES))
fig, axes = plt.subplots(N_MODES,3,figsize=(11,8),constrained_layout=True)
for k in range(N_MODES):
    for j,i in enumerate(indices):
        im=axes[k,j].imshow(ofields[i,k].real.reshape(2**O_GRID[1],2**O_GRID[0]),
            origin='lower',extent=extent,cmap='RdBu_r',vmin=-vmax,vmax=vmax)
        axes[k,j].set(title=f'Branch {k}, α={ALPHAS[i]:.2f}',xlabel='x (mm)',ylabel='y (mm)')
fig.colorbar(im,ax=axes.ravel().tolist(),label='Normalized E_z grid coefficient')
savefig(fig,'ordinary_fields')

indices = [0,len(BFIELDS)//2,len(BFIELDS)-1]
for component in ['magnitude','phase']:
    vmax=max(abs(xfields[i,k]).max() for i in indices for k in range(N_MODES))
    fig,axes=plt.subplots(N_MODES,3,figsize=(11,8),constrained_layout=True)
    for k in range(N_MODES):
        for j,i in enumerate(indices):
            z=xfields[i,k].reshape(2**X_GRID[1],2**X_GRID[0])
            dat=abs(z) if component=='magnitude' else np.ma.masked_where(abs(z)<.05*abs(z).max(),np.angle(z))
            im=axes[k,j].imshow(dat,origin='lower',extent=extent,
                cmap='viridis' if component=='magnitude' else 'twilight',
                vmin=0 if component=='magnitude' else -np.pi,
                vmax=vmax if component=='magnitude' else np.pi)
            axes[k,j].set(title=f'Branch {k}, B={BFIELDS[i]:.2f} T',xlabel='x (mm)',ylabel='y (mm)')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Normalized |H_z|' if component=='magnitude' else 'H_z phase (rad)')
    savefig(fig,'extraordinary_fields_'+component)
''')
M(r'''## X-mode frequency consistency at the paper's magnetic field

At $B_0=0.1$ T, plot $g_k(\omega)/(2\pi)$ against trial frequency for each tracked mode. Zeros are the classical self-consistent frequencies. If VQE was enabled, crosses show the final VQE frequency and its penalty-free Rayleigh mismatch. They are final-solution diagnostics, not samples of the entire VQE search curve. A small scalar mismatch still does not imply a small full field residual.''')
C('''i=int(np.argmin(abs(BFIELDS-.1)))
s=extraordinary(float(BFIELDS[i]))
fig,axes=plt.subplots(1,N_MODES,figsize=(13,3.5),constrained_layout=True)
for branch,ax in enumerate(axes):
    row=xc[(xc.point==i)&(xc.branch==branch)].iloc[0]
    rank=int(row['rank']); root=row.omega
    trial=np.linspace(max(s.r_cutoff()*1.001,root*.94),root*1.06,41)
    mismatch=[]
    for w in trial:
        H=s.build_H(w); ev=np.linalg.eigvalsh(H)
        positive=ev[s._physical_indices(H,ev)]
        mismatch.append((s.c*np.sqrt(positive[rank])-w)/(2*np.pi*1e9))
    ax.plot(trial/(2*np.pi*1e9),mismatch)
    ax.axhline(0,color='k',lw=.7); ax.axvline(row.f_GHz,color='gray',ls=':')
    if len(vqe):
        for _,r in vqe[(vqe.kind=='X')&(vqe.point==i)&(vqe.branch==branch)&(vqe.status=='accepted')].iterrows():
            ax.scatter(r.f_GHz,s.c*np.sqrt(r.raw_energy)/(2*np.pi*1e9)-r.f_GHz,marker='x',color='red')
    ax.set(title=f'Branch {branch}, B={BFIELDS[i]:.2f} T',xlabel='Trial frequency (GHz)',ylabel='g / (2π) (GHz)')
    ax.grid(alpha=.25)
savefig(fig,'extraordinary_self_consistency')
''')
M('''## VQE/reference field comparison and interpretation

When enabled, the next cell compares accepted fields at the paper's operating points after global-phase alignment. Absolute differences share a scale within each polarization. These differences are grid-state errors; the table above reports equation residuals separately.

For the discussion, inspect: (1) density sensitivity and density–field overlap, (2) changes in mode separation and spatial concentration, (3) magnetic-field dependence and complex X-mode structure, and (4) whether accepted VQE points reproduce those trends. Do not infer a direction of change before examining the output. Flag low tracking overlaps, missing VQE markers and failed field checks explicitly. A finer classical-grid check is still needed before claiming continuum accuracy.''')
C('''if len(vqe):
    for kind,marker,values,fields,grid in [('O',1.,ALPHAS,ofields,O_GRID),('X',.1,BFIELDS,xfields,X_GRID)]:
        i=int(np.argmin(abs(values-marker)))
        pts=vqe[(vqe.kind==kind)&(vqe.point==i)&(vqe.status=='accepted')&vqe.branch.notna()]
        if pts.empty:
            print(kind, ': no accepted fields at the paper operating point'); continue
        pairs=[]
        for _,r in pts.iterrows():
            k=int(r.branch); ref=fields[i,k]
            psi=np.load(OUT/f'{kind}_p{i}_rank{int(r["rank"])}.npz')['psi']
            pairs.append((k,ref,phase_align(psi,ref)))
        amp=max(max(abs(r).max(),abs(v).max()) for _,r,v in pairs)
        err=max(abs(v-r).max() for _,r,v in pairs)
        fig,axes=plt.subplots(len(pairs),3,figsize=(11,3*len(pairs)),squeeze=False,constrained_layout=True)
        for j,(k,ref,psi) in enumerate(pairs):
            for col,(z,title) in enumerate([(abs(ref),'Reference magnitude'),(abs(psi),'VQE magnitude'),(abs(psi-ref),'Aligned absolute error')]):
                im=axes[j,col].imshow(z.reshape(2**grid[1],2**grid[0]),origin='lower',extent=extent,
                    vmin=0,vmax=amp if col<2 else max(err,1e-15),cmap='viridis')
                axes[j,col].set(title=f'{kind} branch {k}: {title}',xlabel='x (mm)',ylabel='y (mm)')
                fig.colorbar(im,ax=axes[j,col])
        savefig(fig,kind+'_vqe_field_comparison')
print('Figures, CSV tables, source hashes, configuration, and VQE checkpoints:', OUT)
''')
from _extend_plasma_density_notebook import density_cells
cells.extend(density_cells())
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (.venv)','language':'python','name':'python3'},'language_info':{'name':'python'}})
root=Path(__file__).resolve().parents[1]
path=root/'notebooks/04_plasma_parameter_sweeps.ipynb'
nbf.validate(nb)
if path.exists() and '--force' not in sys.argv:
    raise SystemExit(f'{path} exists and holds executed outputs and manual edits; '
                     'pass --force to overwrite it.')
nbf.write(nb,path)
print(path)
