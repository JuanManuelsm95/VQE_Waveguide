"""Export the actual accepted high-density paper markers without rerunning VQE."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/22_plasma_parameter_sweeps/7162025d6a0a/shared_density/131ecb26fe68'
rows=list(csv.DictReader((BASE/'vqe_diagnostics_with_refinement.csv').open()))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for kind,count in [('O',9),('X',6)]:
    selected=[r for r in rows if r['kind']==kind and float(r['limit'])==9e18 and r['status']=='accepted']
    selected.sort(key=lambda r:(float(r['parameter']),int(r['branch'])))
    assert len(selected)==count
    lines=[f'{kind}-MODE PAPER FIGURE: EXACT SAVED VQE RUNS',
        f'Figure: {kind}_density_sweep_high_density_paper',f'Accepted markers: {count}',
        f'Source directory: {BASE.relative_to(ROOT).as_posix()}',
        'This is a transcription of saved results, not a new optimization or interpolation.',
        'Simulation: noiseless statevector Ry/CX VQE, L-BFGS-B, exact dense expectations and adjoint gradients.',
        'X uses classical lower eigenmodes for deflation; targeted X runs use prior vacuum VQE warm starts.',
        'Only accepted plotted markers are included. This selection is not a success-rate measurement.',
        'Full precision stored numbers follow. No missing diagnostics are reconstructed.',
        'Each NPZ array is exported in full, with its original shape and dtype; complex entries are [real, imag].',
        'SUMMARY: mode | density_m^-3 | frequency_GHz | frequency_error_percent | field_residual_percent | seed | layers']
    details=[]
    for r in selected:
        rank=int(float(r['rank'])); point=int(r['point'])
        if r['stage']=='targeted retry': d=BASE/'targeted_refinement/O_mode2'
        elif r['stage']=='near R cutoff': d=BASE/f'targeted_refinement/X_mode{rank}_near_cutoff'
        else: d=None
        if d:
            record=d/f"attempt_{int(float(r['attempt'])):03d}.json"
        else:
            parent=BASE/'retries_0ed7425b05ae' if float(r['layers_base'])==12 else BASE
            record=parent/f'{kind}_Nmax_9e+18/{kind}_p{point}_rank{rank}.json'
        data=json.loads(record.read_text())
        assert data['status']=='accepted'
        assert float(r['f_GHz'])==data['f_GHz']
        checkpoint=record.with_suffix('.npz'); assert checkpoint.exists()
        arrays=np.load(checkpoint,allow_pickle=False)
        nqubits=7
        layers=arrays['params'].size//nqubits
        assert arrays['params'].size==nqubits*layers
        lines.append(' | '.join(map(str,[rank,data['parameter'],data['f_GHz'],data['frequency_error_pct'],data['field_residual_pct'],data['seed'],layers])))
        parts=[f'\nRUN: mode {rank}, density {data["parameter"]!r} m^-3',
            f'JSON checkpoint: {record.relative_to(BASE)}',f'JSON SHA256: {sha(record)}',
            f'NPZ checkpoint: {checkpoint.relative_to(BASE)}',f'NPZ SHA256: {sha(checkpoint)}',
            f'Circuit: {nqubits} qubits; {layers} layers (counted from saved parameters).',
            'EXACT RUN RECORD:',record.read_text(),'PLOTTED TABLE ROW (original CSV strings):',json.dumps(r,indent=2),
            'FULL CHECKPOINT ARRAYS:']
        for key in arrays.files:
            arr=arrays[key]
            value=np.stack([arr.real,arr.imag],axis=-1).tolist() if np.iscomplexobj(arr) else arr.tolist()
            parts += [f'{key}: shape={arr.shape}, dtype={arr.dtype}, complex_pairs={np.iscomplexobj(arr)}',json.dumps(value,allow_nan=False)]
        details.extend(parts)
    lines+=details
    for rel in ['metadata.json','retries_0ed7425b05ae/metadata.json','targeted_refinement/settings.json']:
        p=BASE/rel
        lines+=['\nCONFIGURATION RECORD: '+rel,p.read_text()]
    out=BASE/f'{kind}_density_sweep_high_density_paper_exact_runs.txt'
    out.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    assert out.read_text().count('\nRUN: ')==count
    print(f'{out.name}: {count} markers; {out.stat().st_size} bytes; every frequency matches its JSON checkpoint exactly.')
