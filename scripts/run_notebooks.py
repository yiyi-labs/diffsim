"""Execute current research cells in memory using this interpreter. Never save over source files."""
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT=Path(__file__).resolve().parents[1]
NAMES=('lptn','sindy','ode','export')
def run(name):
    path=ROOT/'notebooks'/(name+'.ipynb')
    book=nbformat.read(path,as_version=4)
    nbformat.validate(book)
    cells=[c for c in book.cells if c.cell_type=='code']
    for c in cells:
        compile(c.source,str(path),'exec')
        assert '%%writefile' not in c.source
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv[0]=sys.executable
    km.kernel_spec.argv.insert(1,'-B')
    client=NotebookClient(book,km=km,timeout=180,resources={'metadata':{'path':str(path.parent)}})
    try:
        client.execute()
        assert all(c.execution_count is not None for c in cells)
        print(name,len(cells),'research cells passed')
    finally:
        if km.has_kernel:km.shutdown_kernel(now=True)
if __name__=='__main__':
    for arg in sys.argv[1:] or NAMES:
        name=arg.removesuffix('.ipynb')
        if name not in NAMES:raise ValueError(name)
        run(name)
