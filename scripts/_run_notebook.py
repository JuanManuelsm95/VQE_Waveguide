"""Execute a notebook in place, embedding outputs (nbconvert-free).

Usage:  ./.venv/bin/python scripts/_run_notebook.py notebooks/<name>.ipynb
"""
import sys

import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                        resources={"metadata": {"path": path.rsplit("/", 1)[0]}})
client.execute()
nbformat.write(nb, path)
print(f"executed {path} ({len(nb.cells)} cells)")
