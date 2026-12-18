"""Draw Fig. `vacuum_fields`: the analytical vacuum cutoff modes of the guide.

    python paper/make_vacuum_mode_fields.py

writes paper/figs/vacuum_mode_fields.pdf and .png.

No VQE run and no data file enter this figure. It plots the closed-form
cutoff modes of the empty 15 x 10 mm perfectly conducting guide:

    top row     TM_mn:  E_z = sin(m pi x / Lx) sin(n pi y / Ly),  m, n >= 1
    bottom row  TE_mn:  H_z = cos(m pi x / Lx) cos(n pi y / Ly),  (m, n) != (0, 0)

both with cutoff  f_mn = (c/2) sqrt((m/Lx)^2 + (n/Ly)^2)  (Eq. vacuum_tm).
The three lowest modes of each family are shown, normalised to unit maximum.
The sign is arbitrary (caption); the natural sign of the formulas above is used.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent / 'figs'

C = 299_792_458.0      # speed of light, m/s
LX, LY = 15e-3, 10e-3  # guide cross-section, m (same as every paper run)
N_PIX = 400            # samples per axis of the plotted field

TM_MODES = [(1, 1), (2, 1), (1, 2)]
TE_MODES = [(1, 0), (0, 1), (1, 1)]


def cutoff_ghz(m, n):
    return C / 2 * np.hypot(m / LX, n / LY) / 1e9


def field(kind, m, n, x, y):
    X, Y = np.meshgrid(x, y)
    trig = np.sin if kind == 'TM' else np.cos
    f = trig(m * np.pi * X / LX) * trig(n * np.pi * Y / LY)
    return f / np.abs(f).max()


def main():
    # The submitted figure uses Inter for text (math stays DejaVu). Register the
    # system files directly: matplotlib's font cache may predate the install.
    for path in font_manager.findSystemFonts():
        if Path(path).name.startswith('Inter-'):
            font_manager.fontManager.addfont(path)
    if 'Inter' in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams['font.family'] = 'Inter'
    else:
        print('Inter not installed; using the default font')
    plt.rcParams.update({'font.size': 10})   # Type 3 fonts, as in the submitted PDF

    x = np.linspace(0, LX, N_PIX)
    y = np.linspace(0, LY, N_PIX)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.9), layout='constrained')
    rows = [('TM', TM_MODES, r'$E_z$ (normalized)'),
            ('TE', TE_MODES, r'$H_z$ (normalized)')]
    for row, (kind, modes, label) in zip(axes, rows):
        for ax, (m, n) in zip(row, modes):
            im = ax.imshow(field(kind, m, n, x, y), origin='lower', cmap='RdBu_r',
                           vmin=-1, vmax=1, extent=(0, LX * 1e3, 0, LY * 1e3),
                           interpolation='bilinear')
            ax.set_title(rf'{kind}$_{{{m}{n}}}$, $f_c = {cutoff_ghz(m, n):.2f}$ GHz',
                         fontsize=10)
            ax.set_xticks([0, 5, 10, 15])
            ax.set_yticks([0, 5, 10])
        row[0].set_ylabel(r'$y$ (mm)')
        fig.colorbar(im, ax=row, label=label, ticks=np.linspace(-1, 1, 5),
                     fraction=0.05, pad=0.02)
    for ax in axes[1]:
        ax.set_xlabel(r'$x$ (mm)')

    OUT.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'vacuum_mode_fields.{ext}', dpi=300)
    for kind, modes, _ in rows:
        for m, n in modes:
            print(f'{kind}{m}{n}: f_c = {cutoff_ghz(m, n):.4f} GHz')
    print('wrote', OUT / 'vacuum_mode_fields.pdf')


if __name__ == '__main__':
    main()
