import json, hashlib, os, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .dynamics import ARCHIVE, frozen_th
from .records import profile, restarts
import torch
from core.lptn import PhysicsLPTN
from core.sindy import SINDy

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
OUT=PROJECT/os.getenv("SPNODE_OUT","runs/rebuild")
SPLITS=json.loads((ARCHIVE/"splits.json").read_text())
SEEDS=(11,22,33)
def inner(f):
    return np.random.default_rng(73019).permutation(sorted(SPLITS[f]['train'])).tolist()
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,default=lambda a:a.tolist(),ensure_ascii=False,indent=2),encoding='utf8')
def path(f,m,s):
    if m=='TH': return ARCHIVE/f/str(s)/'TH.pt'
    return OUT/f/(m+'.pt')
def load(f,m,s):
    if m=='TH':return frozen_th(f,s)[0]
    d=torch.load(ARCHIVE/f/(m+'.pt'),weights_only=True,map_location='cpu')
    net=PhysicsLPTN(**d['cfg']) if m=='LPTN' else SINDy(d['state']['coef'].numpy())
    net.load_state_dict(d['state'])
    return net.eval().requires_grad_(False)
def parallel(fn,args):
    import time
    t=time.time()
    with ThreadPoolExecutor(max_workers=int(os.getenv('SPNODE_WORKERS','4'))) as pool:
        from concurrent.futures import as_completed
        for future in as_completed([pool.submit(fn,*a) for a in args]):
            print(round(time.time()-t,1),future.result(),flush=True)
