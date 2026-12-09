"""Execute notebooks/01-04 in order and refresh the website data.

    .venv\\Scripts\\python.exe scripts/run_notebooks.py            # all four
    .venv\\Scripts\\python.exe scripts/run_notebooks.py 01 03      # selected ones

The .ipynb file is rewritten every few seconds while it runs, so opening it
(Jupyter: File > Reload Notebook from Disk) shows the outputs produced so far.
Training cells also store one checkpoint per configuration / seed under
artifacts/checkpoints/notebooks/, so an interrupted run resumes where it stopped.
Requires the packages in requirements-notebooks.txt.
"""
import os, sys, time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]


class LiveClient(NotebookClient):
    """NotebookClient that saves the notebook after each cell and every `every` seconds of output."""

    def __init__(self, nb, path, every=5.0, **kw):
        super().__init__(nb, on_cell_executed=lambda **_: self.save(True), **kw)
        self.path, self.every, self.last = path, every, 0.0

    def save(self, force=False):
        now = time.monotonic()
        if force or now - self.last >= self.every:
            tmp = self.path.with_name(self.path.name + '.tmp')
            nbformat.write(self.nb, tmp)
            os.replace(tmp, self.path)
            self.last = now

    def process_message(self, msg, cell, cell_index):
        out = super().process_message(msg, cell, cell_index)
        self.save()
        return out


def run(path):
    nb = nbformat.read(path, as_version=4)
    for c in nb.cells:                       # start clean so outputs of an older run never mix in
        if c.cell_type == 'code': c.outputs, c.execution_count = [], None
    client = LiveClient(nb, path, timeout=None, kernel_name='python3', resources={'metadata': {'path': str(path.parent)}})
    t = time.perf_counter()
    try:
        client.execute()
    finally:
        client.save(True)
    print(f'{path.name}: {time.perf_counter() - t:.0f} s', flush=True)


if __name__ == '__main__':
    wanted = [a[:2] for a in sys.argv[1:]] or ['01', '02', '03', '04']
    for path in sorted((root / 'notebooks').glob('*.ipynb')):
        if path.name[:2] in wanted: run(path)
