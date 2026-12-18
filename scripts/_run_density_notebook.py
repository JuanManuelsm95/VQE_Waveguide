"""Execute notebook 04 (plasma parameter sweeps), saving outputs even if a long density VQE cell fails."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parents[1]
path=root/'notebooks/04_plasma_parameter_sweeps.ipynb'
nb=nbformat.read(path,as_version=4)
client=NotebookClient(nb,timeout=14400,kernel_name='python3',
    resources={'metadata':{'path':str(root/'notebooks')}})
try:
    client.execute()
finally:
    nbformat.write(nb,path)
print('Executed',path,'with',len(nb.cells),'cells')
