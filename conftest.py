"""Make the repository root importable for the test suite.

Both ``src`` (installed via ``pip install -e .``) and ``scripts`` (not a
distributed package) are imported by the tests.  ``python -m pytest`` puts the
current directory on ``sys.path`` and so hides the difference, but a bare
``pytest`` -- which is what CI runs -- does not, and ``import scripts`` fails.
Inserting the root here makes both invocations behave the same.
"""

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
