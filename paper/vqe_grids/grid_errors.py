"""Two-panel grid-study figure (Gaussian plasma, N0=9e18 m^-3): VQE error against the fine-grid reference
(left) and against the same-grid classical reference f_ref (right).

Reads only summary.csv and fine_comparison.csv (written by report.py and
references.py from results/vqe_grids/26fc42bb3e00). Writes grid_errors.{pdf,png}.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
colors = ['#1667a3', '#c44c10', '#138268']
markers = 'os^'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#60707a', 'pdf.fonttype': 42})

summary = pd.read_csv(HERE / 'summary.csv')
fine = pd.read_csv(HERE / 'fine_comparison.csv')
fine = fine[fine.density_1e18.isin([0, 9])].copy()
fine['q'] = fine.nx + fine.ny

# Same-grid error: median of the signed per-state difference f_VQE - f_ref
# (the quantity tabulated as Delta f_VQE), taken in absolute value.
s = summary[(summary.kind != 'X') & summary.median_GHz.notna()].copy()
s['same_pct'] = 100 * s.median_Hz.abs() / (s.ref_GHz * 1e9)
fine = fine.merge(s[['kind', 'nx', 'ny', 'density_1e18', 'k', 'same_pct', 'median_GHz']],
                  on=['kind', 'nx', 'ny', 'density_1e18', 'k'], suffixes=('', '_s'))
np.testing.assert_allclose(fine.median_GHz, fine.median_GHz_s, rtol=1e-13)
fine['fine_pct'] = 100 * (fine.median_GHz - fine.fine_GHz).abs() / fine.fine_GHz
assert len(fine) == 35  # 6 grids x 3 modes x 2 media, minus plasma mode 2 on 9 qubits

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), layout='constrained')
for ax, col, title in zip(axes, ['fine_pct', 'same_pct'],
                          [r'$|f_{\mathrm{VQE}}-f_{\mathrm{fine}}|/f_{\mathrm{fine}}$',
                           r'$|f_{\mathrm{VQE}}-f_{\mathrm{ref}}|/f_{\mathrm{ref}}$']):
    for k in range(3):
        t = fine[(fine.k == k) & (fine.density_1e18 == 9)].sort_values('q')
        ax.plot(t.q, t[col], marker=markers[k], color=colors[k], ms=5, lw=1.4,
                label=f'Mode {k}')
    ax.set_yscale('log')
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(4, 10), ['4', '5', '6', '7', '8', '9'])
    ax.set_xlabel('Spatial qubits')
    ax.grid(alpha=.22, which='major')
axes[0].set_ylabel('Relative error (%)')
axes[0].set_ylim(.05, 16)
axes[0].set_yticks([.05, .1, .2, .5, 1, 2, 5, 10], ['0.05', '0.1', '0.2', '0.5', '1', '2', '5', '10'])
axes[1].set_ylim(5e-12, 3e-2)
axes[1].set_yticks(10.0 ** np.arange(-11, 0, 2))

fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=3, frameon=False)
for suffix in ['png', 'pdf']:
    fig.savefig(HERE / f'grid_errors.{suffix}', dpi=300, bbox_inches='tight')

pd.set_option('display.width', 200)
print(fine.sort_values(['density_1e18', 'k', 'q'])[['density_1e18', 'k', 'q', 'fine_pct', 'same_pct']].to_string())
