"""Generate manuscript panels from the new campaign and archived X-mode attempts."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
from study import out, profile, omode_operator, frequency

plt.rcParams.update({'font.size':9,'font.family':'serif','pdf.fonttype':42,
                     'axes.spines.right':False,'axes.spines.top':False})
blue, orange = '#185887','#b24719'

def panel(ax,groups,labels,color):
    for i,y in enumerate(groups):
        m = np.median(y)
        print(labels[i],len(y),min(y),m,max(y))
        ax.scatter(i+np.linspace(.08,.27,len(y)),y,s=11,color=color,alpha=.64,linewidth=0)
        ax.errorbar(i,m,yerr=[[m-min(y)],[max(y)-m]],fmt='D',ms=4,capsize=4,color=color)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_xlim(-.4,len(labels)-.5)
    ax.set_yscale('log')
    ax.grid(axis='y',alpha=.23)
    ax.set_axisbelow(True)

fig,axes=plt.subplots(1,2,figsize=(6.6,2.85),layout='constrained')
data=np.loadtxt(out/'starts.csv',delimiter=',',skiprows=1)
assert len(data)==30
groups=[]
for peak in (0,4.5,9):
    runs=data[data[:,0]==peak]
    eig=np.sort(eigsh(omode_operator(4,3,Ne_func=profile(peak)),k=2,
                      sigma=0,return_eigenvectors=False))
    assert np.isclose(frequency(eig[0]),runs[0,2],rtol=1e-10)
    hits=(runs[:,6]==1)&(runs[:,3]<frequency(eig.mean()))
    print('misses',runs[~hits,1], 'residual failures',sum(runs[:,6]==0))
    groups.append((runs[hits,3]-runs[hits,2])/1000)
panel(axes[0],groups,['0','4.5','9'],blue)
axes[0].set(xlabel=r'$N_0$ ($10^{18}$ m$^{-3}$)',ylabel=r'$f_{mathrm{VQE}}-f_{mathrm{ref}}$ (kHz)',title='(a)  Lowest O mode')
archive=out.parents[1]/'results/xmode_paper_refinement/f61d1e85d041'
rows=[]
for path in sorted(archive.glob('k[01]_attempt_*.json')):
    d=json.loads(path.read_text())
    r=d['field_residual_pct'] if d['status']=='accepted' else 100*d['diagnostics']['relative_residual']
    rows.append([d['k'],d['effective_layers'],d['seed'],r])
np.savetxt(out/'x_starts.csv',rows,delimiter=',',header='mode,layers,seed,residual_pct',comments='',fmt=['%d','%d','%d','%.12g'])
groups=[[r for k,l,s,r in rows if l==depth] for depth in (12,16,13,17)]
assert [sum(v<=1 for v in group) for group in groups]==[1,1,4,6]
panel(axes[1],groups,['0, 12','0, 16','1, 13','1, 17'],orange)
axes[1].axhline(1,ls='--',color='.35',lw=1)
axes[1].set(xlabel=r'Mode $k$, layers $L_k$',ylabel='Field residual (%)',title='(b)  X modes')
fig.savefig(out/'initialization.pdf')
