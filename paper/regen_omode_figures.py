"""Re-export the ordinary-mode figures of Section 4 from the updated figdata.

Runs the setup cell and the three ordinary-mode figure cells of
``paper/numerical_results_figures.ipynb`` verbatim, so the exported PDFs stay
byte-for-byte consistent in style with the figures the notebook produces. No
plotting code is duplicated here: the cells are read from the notebook. Nothing
is written back into the notebook, and the extraordinary-mode figures and the
two native-benchmark figures are not touched.

Run ``paper/rebuild_omode_figdata.py`` first.

Usage (from the repository root, WSL project environment):
    ./.venv/bin/python paper/regen_omode_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'paper/numerical_results_figures.ipynb'

SETUP_CELL = 1
# Figure 2 (gaussian_modes), Figure 3 (ordinary_fields), Figure 6 (field_residuals).
FIGURE_CELLS = [5, 7, 13]
EXPECTED = {5: 'gaussian_modes', 7: 'ordinary_fields', 13: 'field_residuals'}


def main():
    cells = json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
    namespace = {'__name__': '__main__', 'display': lambda *a, **k: None}

    setup = ''.join(cells[SETUP_CELL]['source'])
    setup = '\n'.join(line for line in setup.splitlines()
                      if not line.strip().startswith('%'))
    exec(compile(setup, f'cell{SETUP_CELL}', 'exec'), namespace)

    for index in FIGURE_CELLS:
        source = ''.join(cells[index]['source'])
        if EXPECTED[index] not in source:
            raise SystemExit(f'cell {index} no longer produces {EXPECTED[index]}; '
                             'the notebook layout changed — re-check the indices')
        exec(compile(source, f'cell{index}', 'exec'), namespace)
        print(f'cell {index}: re-exported {EXPECTED[index]}.pdf / .png')


if __name__ == '__main__':
    sys.exit(main())
