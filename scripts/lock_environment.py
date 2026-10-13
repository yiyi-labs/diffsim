from pathlib import Path
from importlib.metadata import version,requires
import json,platform,sys
root=Path(__file__).resolve().parents[1]
names=['numpy','scipy','pandas','torch','PyYAML','fastapi','uvicorn','pytest','httpx','pypdf','requests','matplotlib']
seen={}
from packaging.requirements import Requirement
def visit(name):
    key=name.lower().replace('_','-')
    if key in seen:return
    seen[key]=version(name)
    for text in requires(name) or []:
        r=Requirement(text)
        if r.marker is None or r.marker.evaluate({'extra':''}):visit(r.name)
for name in names:visit(name)
(root/'requirements-lock.txt').write_text('# Windows Python 3.10 environment; CPU PyTorch\n--extra-index-url https://download.pytorch.org/whl/cpu\n'+'\n'.join(f'{k}=={v}' for k,v in sorted(seen.items()))+'\n',encoding='utf-8')
(root/'artifacts/environment.json').write_text(json.dumps({'python':sys.version,'platform':platform.platform(),'dependencies':seen},indent=2),encoding='utf-8')
print('Locked',len(seen),'distributions')
