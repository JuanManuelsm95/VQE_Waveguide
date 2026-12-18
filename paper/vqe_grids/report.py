"""Generate manuscript density figures and the grid comparison from checkpoints."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import make_density_scans as scans
import hashlib
ROOT=scans.ROOT
OUT=ROOT/'results/vqe_grids/26fc42bb3e00'


colors=['#1667a3','#c44c10','#138268']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#60707a','pdf.fonttype':42})

def collect():
    meta=(OUT/'metadata.json').read_text()
    assert hashlib.sha256(meta.encode()).hexdigest()[:12]==OUT.name
    for name,digest in json.loads(meta).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    rows=[]
    for path in sorted(OUT.glob('*_*.json')):
        entry=json.loads(path.read_text())
        kind,a,b,d,i=entry['job']
        for r in entry['rows']:
            r.pop('params',None)
            rows.append(dict(kind=kind,nx=3 if kind=='X' else a,ny=b,density_1e18=d,rep=i,**r))
    assert len(list(OUT.glob('*_*.json')))==170
    df=pd.DataFrame(rows)
    df['error_Hz']=(df.f-df.ref)*1e9
    df['residual_pct']=100*df.res
    df.to_csv(HERE/'attempts.csv',index=False)
    summary=[]
    for keys,g in df.groupby(['kind','nx','ny','density_1e18']):
        for k in range(3):
            trials=g[g.k==k]
            if keys[0]=='X' and trials.empty:continue
            a=trials[trials.ok]
            assert a.rep.is_unique
            assert (a.res<= (.01 if keys[0]=='X' else .05)).all() and (a.fidelity>.99).all()
            summary.append([*keys,k,trials.ref.median() if len(trials) else np.nan,
                            a.f.median(),a.error_Hz.min(),a.error_Hz.median(),a.error_Hz.max(),
                            a.error_Hz.abs().median(),a.residual_pct.median()])
    result=pd.DataFrame(summary,columns='kind nx ny density_1e18 k ref_GHz median_GHz min_Hz median_Hz max_Hz median_abs_Hz median_residual_pct'.split())
    # Use the same discrete operator for both iteration budgets.
    for k in range(3):
        same=(result.nx==5)&(result.ny==4)&(result.density_1e18==9)&(result.k==k)
        result.loc[same,'ref_GHz']=result.loc[same,'ref_GHz'].max()
    result.to_csv(HERE/'summary.csv',index=False)
    return df[df.ok],result

def save(fig,path):
    for suffix in ['png','pdf']:
        fig.savefig(path.with_suffix('.'+suffix),dpi=300,bbox_inches='tight')
    plt.close(fig)

def density(kind,df,folder):
    is_o=kind=='O'
    data=df[(df.kind==kind)&(df.nx==(4 if is_o else 3))&(df.ny==3)]
    branches,R=scans.classical(kind)
    original=scans.markers(kind)
    bars=[]
    if is_o:
        refined=pd.read_csv(HERE/'fine_comparison.csv')
        refined=refined[(refined.nx==4)&(refined.ny==3)]
    else:
        refined=pd.read_csv(HERE/'x_refinement.csv')
        refined=refined[refined.N==64].rename(columns={'GHz':'fine_GHz'})
    fig,ax=plt.subplots(figsize=(7.1,4.35),layout='constrained')
    for k,color in enumerate(colors):
        n,f=branches[k]
        ax.plot(n/1e18,f,color=color,lw=1.6,label=f'Mode {k}')
        for n0,f0,*_ in original[k]:
            d=round(n0/1e18,4)
            if not is_o and d:
                f0=json.loads((ROOT/f'results/xmode_scan_tight_bisection/7965045abfea/k{k}.json').read_text())['f_GHz']
            a=data[(data.k==k)&(data.density_1e18==d)]
            assert len(a)==(10 if is_o else 5)
            ax.plot(d,f0,'o',mfc='white',mec=color,ms=7,mew=1.5)
            fine=refined.loc[(refined.k==k)&(refined.density_1e18==d),'fine_GHz'].item()
            coarse=a.ref.mean()
            np.testing.assert_allclose(a.ref,coarse,rtol=1e-11)
            shift=fine-coarse
            lo=min(f0,a.f.min())+min(0.,shift)
            hi=max(f0,a.f.max())+max(0.,shift)
            bars.append([kind,d,k,f0,a.f.min(),a.f.max(),coarse,fine,shift*1000,lo,hi])
            ax.errorbar(d,f0,yerr=[[f0-lo],[hi-f0]],fmt='none',
                        ecolor=color,capsize=4,elinewidth=1.2,capthick=1,zorder=4)
    if not is_o:
        assert max(abs(scans.r_cutoff_ghz(n)-f) for n,f in R.items())<1e-6
        x=np.linspace(0,9,400)
        ax.plot(x,scans.r_cutoff_ghz(x*1e18),'--',color='#384453',label='R cutoff')
    ax.set(xlim=(-.28,9.28),xlabel=r'Peak density $N_0$ ($10^{18}$ m$^{-3}$)',ylabel='Cutoff frequency (GHz)')
    ax.grid(alpha=.2)
    handles=ax.get_legend_handles_labels()[0]
    handles.append(Line2D([],[],marker='o',mfc='white',color='#444',ls='',label='VQE'))
    ax.legend(handles=handles,ncol=len(handles),loc='lower center',bbox_to_anchor=(.5,1),
              frameon=False,fontsize=9,columnspacing=1.3,handlelength=1.7)
    save(fig,folder/f'{kind.lower()}_mode_density_scan')

    return bars

def grid_plot(table):
    fine=pd.read_csv(HERE/'fine_comparison.csv')
    fine['error_pct']=100*(fine.median_GHz-fine.fine_GHz).abs()/fine.fine_GHz
    fine.to_csv(HERE/'fine_comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.6,3.8),sharey=True,layout='constrained')
    for ax,d in zip(axes,[0,9]):
        for k,c,marker in zip(range(3),colors,'os^'):
            t=fine[(fine.density_1e18==d)&(fine.k==k)]
            orig=table[(table.kind!='X')&(table.density_1e18==d)&(table.k==k)&table.median_GHz.notna()]
            np.testing.assert_allclose(t.median_GHz,orig.median_GHz,rtol=1e-13)
            ax.plot(t.nx+t.ny,t.error_pct,marker+'-',color=c,label=f'Mode {k}',ms=5)
        ax.set_title('Vacuum' if not d else r'Gaussian plasma, $N_0=9\times10^{18}$ m$^{-3}$',fontsize=10)
        ax.set_xticks(range(4,10),['4','5','6','7','8','9*' if d else '9'])
        ax.set_xlabel('Spatial qubits')
        ax.set_yscale('log')
        ticks=[.05,.1,.2,.5,1,2,5,10]
        ax.set_yticks(ticks,[str(v) for v in ticks])
        ax.set_ylim(.045,16)
        ax.grid(alpha=.22,which='major')
    axes[0].set_ylabel('Absolute error vs. fine grid (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
    fig.supxlabel('Classical reference on a 256 × 128 grid.  * Extended iteration budget.',fontsize=9)
    save(fig,HERE/'grid_comparison')

def generate(folder):
    df,table=collect()
    rows=[row for kind in 'OX' for row in density(kind,df,folder)]
    assert len(rows)==15
    pd.DataFrame(rows,columns='kind density_1e18 k marker_GHz repeat_min_GHz repeat_max_GHz coarse_GHz fine_GHz shift_MHz lower_GHz upper_GHz'.split()).to_csv(HERE/'scan_bars.csv',index=False)
    grid_plot(table)

if __name__=='__main__':generate(HERE)
