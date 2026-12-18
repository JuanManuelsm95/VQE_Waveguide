"""Re-export the extraordinary-mode figures of Section 4 from the updated figdata.

Runs the setup cell and the extraordinary-mode figure cells of
``paper/numerical_results_figures.ipynb`` verbatim, so the exported PDFs stay
consistent in style with the figures the notebook produces. The field-residual
figure is included because it plots the extraordinary series alongside the
ordinary one and must be re-exported whenever either changes.

Run ``paper/rebuild_xmode_figdata.py`` first.

Usage (from the repository root, WSL project environment):
    ./.venv/bin/python paper/regen_xmode_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'paper/numerical_results_figures.ipynb'

SETUP_CELL = 1
EXPECTED = {9: 'extraordinary_frequencies',
            11: 'extraordinary_real_fields',
            13: 'field_residuals'}


def main():
    cells = json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
    namespace = {'__name__': '__main__', 'display': lambda *a, **k: None}

    setup = ''.join(cells[SETUP_CELL]['source'])
    setup = '\n'.join(line for line in setup.splitlines()
                      if not line.strip().startswith('%'))
    exec(compile(setup, f'cell{SETUP_CELL}', 'exec'), namespace)

    for index, name in EXPECTED.items():
        source = ''.join(cells[index]['source'])
        if name not in source:
            raise SystemExit(f'cell {index} no longer produces {name}; '
                             'the notebook layout changed — re-check the indices')
        exec(compile(source, f'cell{index}', 'exec'), namespace)
        print(f'cell {index}: re-exported {name}.pdf / .png')


if __name__ == '__main__':
    sys.exit(main())
