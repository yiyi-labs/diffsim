"""Download only official public sources; never read user credentials."""
from pathlib import Path
import json, zipfile, requests, hashlib

ROOT = Path(__file__).resolve().parents[1]
raw = ROOT / 'data/raw'
raw.mkdir(parents=True, exist_ok=True)
manifest = ROOT / 'data/manifests'
manifest.mkdir(parents=True, exist_ok=True)
session = requests.Session()

def get(url, target):
    response = session.get(url, timeout=90, stream=True)
    response.raise_for_status()
    with target.open('wb') as f:
        for chunk in response.iter_content(1024*1024):
            f.write(chunk)
    return target

meta_url = 'https://www.kaggle.com/api/v1/datasets/view/wkirgsn/electric-motor-temperature'
r = session.get(meta_url, timeout=60)
if r.ok:
    try:
        meta = r.json()
        (manifest / 'official_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Kaggle metadata retrieved', flush=True)
    except ValueError:
        print('Kaggle metadata returned non-JSON; record license manually', flush=True)
if not (raw / 'measures_v2.csv').exists():
    archive = get('https://www.kaggle.com/api/v1/datasets/download/wkirgsn/electric-motor-temperature', raw/'official_dataset.zip')
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if Path(n).name == 'measures_v2.csv']
        if len(names) != 1:
            raise RuntimeError(f'Unexpected official archive members: {z.namelist()}')
        with z.open(names[0]) as source, (raw/'measures_v2.csv').open('wb') as out:
            import shutil
            shutil.copyfileobj(source, out)
    print('Official dataset extracted', flush=True)
api = session.get('https://api.github.com/repos/wkirgsn/thermal-nn/commits/master', timeout=60)
if not api.ok:
    api = session.get('https://api.github.com/repos/wkirgsn/thermal-nn/commits/main', timeout=60)
api.raise_for_status()
commit = api.json()['sha']
third = ROOT/'third_party/thermal_nn'
third.mkdir(parents=True, exist_ok=True)
tree = session.get(f'https://api.github.com/repos/wkirgsn/thermal-nn/git/trees/{commit}?recursive=1', timeout=60).json()
files = [x['path'] for x in tree.get('tree',[]) if x['type']=='blob' and (x['path'].endswith(('.py','.ipynb')) or 'LICENSE' in x['path'].upper() or x['path']=='README.md')]
for name in files:
    dest=third/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    get(f'https://raw.githubusercontent.com/wkirgsn/thermal-nn/{commit}/{name}',dest)
(third/'provenance.json').write_text(json.dumps({'repository':'https://github.com/wkirgsn/thermal-nn','commit':commit,'files':files},indent=2),encoding='utf-8')
print('TNN source pinned', commit, files, flush=True)
