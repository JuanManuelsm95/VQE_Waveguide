"""Draw the ordinary- and extraordinary-mode field figures of the paper.

Reads the accepted VQE states in ``paper/figdata/omode_vqe.json`` (Gaussian
plasma, 16 x 8 grid) and ``paper/figdata/xmode_vqe.json`` (8 x 8 grid), which
``rebuild_omode_figdata.py`` and ``rebuild_xmode_figdata.py`` transcribe from
the run archives. Nothing is optimised here. Writes ``ordinary_fields`` and
``extraordinary_real_fields`` as PDF and 300-dpi PNG to ``paper/results_figures/``.

The fields are plotted cell-centred, without interpolation, on one signed colour
scale per figure. For the X modes only the real part is shown.

Usage (from the repository root):
    python paper/make_field_figures.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
OUT = PAPER / 'results_figures'

plt.rcParams.update({
    'font.size': 10, 'axes.spines.top': False,
    'axes.spines.right': False, 'savefig.bbox': 'tight',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})


def finish(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=300)
    plt.close(fig)
    print(f'wrote {(OUT / name).relative_to(ROOT)}.pdf / .png')


def field_panels(arrays, titles):
    """Shared signed scale, cell-centred data, no interpolation or phase changes."""
    assert len(arrays) == len(titles) == 3
    vmax = max(np.abs(a).max() for a in arrays)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout='constrained')
    for ax, a, title in zip(axes, arrays, titles):
        assert np.isfinite(a).all()
        im = ax.imshow(a, origin='lower', extent=[0, 15, 0, 10],
                       interpolation='nearest', cmap='RdBu',
                       vmin=-vmax, vmax=vmax, aspect='equal')
        ax.set(title=title, xlabel='$x$ (mm)', ylabel='$y$ (mm)',
               xticks=[0, 5, 10, 15], yticks=[0, 5, 10])
    fig.colorbar(im, ax=axes, shrink=.8, label='Normalized grid amplitude')
    return fig


def main():
    O = json.loads((PAPER / 'figdata/omode_vqe.json').read_text())
    X = json.loads((PAPER / 'figdata/xmode_vqe.json').read_text())
    OUT.mkdir(exist_ok=True)

    # Ordinary modes: real fields stored as (Ny, Nx) = (8, 16) arrays.
    arrays = [np.array(m['field']) for m in O['plasma']]
    assert all(a.shape == (8, 16) for a in arrays)
    assert all(np.isclose(np.linalg.norm(a), 1) for a in arrays)
    finish(field_panels(arrays, [f'Gaussian mode {m["k"]}' for m in O['plasma']]),
           'ordinary_fields')

    # Extraordinary modes: complex states of 64 amplitudes, real part shown.
    states = [np.array(m['psi_re']) + 1j * np.array(m['psi_im']) for m in X['modes']]
    assert all(len(psi) == 64 and np.isclose(np.linalg.norm(psi), 1) for psi in states)
    arrays = [psi.real.reshape(8, 8) for psi in states]
    finish(field_panels(arrays, [f'Re mode {m["k"]}' for m in X['modes']]),
           'extraordinary_real_fields')


if __name__ == '__main__':
    main()
