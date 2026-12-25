"""Shared development roster. External validation and test data stay sealed."""
from functools import lru_cache
import math
from .common import *
from .records import streams
from core.data import load_raw
from th.model import DATA,LOCK,WEIGHTS,blocks,load as thermal
import pandas as pd
from . import engine as en

PROD=PROJECT/'artifacts'/'spnode'
def read(p):return json.loads(p.read_bytes())
SOURCE=read(PROD/'source.json')
IDS=sorted(SOURCE['train'])
ORDER=SOURCE['train']
D='D_linear'
def verify_source():
    assert len(IDS)==len(set(IDS))==49
    assert sha(WEIGHTS)==SOURCE['TH']==LOCK['weights_sha256']
    assert sha(WEIGHTS.with_suffix('.json'))==SOURCE['log']==LOCK['log_sha256']
    split=DATA/'manifests'/'splits.json'
    assert sha(split)==SOURCE['splits']==LOCK['splits_sha256'] and sorted(read(split)['train'])==IDS
    assert all(sha(DATA/'processed'/f'profile_{i}.npz')==SOURCE['data'][str(i)] for i in IDS)
    assert ORDER==np.random.default_rng(73019).permutation(IDS).tolist()
    for f,x in SPLITS.items():
        assert sorted(x['train']+x['validation'])==IDS and not set(x['train'])&set(x['validation'])
    for g in 'fr':
        assert sorted(i for f,x in SPLITS.items() if f[0]==g for i in x['validation'])==IDS
@lru_cache(49)
def data(i):
    if i not in IDS:raise ValueError('Only the 49 development profiles are allowed')
    return profile(i)
@lru_cache(49)
def enrich(i):
    p=data(i).copy()
    p['raw']=load_raw(i)[0]
    return p
def outcsv(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(d).to_csv(path,index=False,encoding='utf-8-sig',float_format='%.14g',na_rep='NA')
def rms(x,axis=None):return np.sqrt(np.mean(np.square(x),axis=axis))
def ratio(x,y):return x/y if y else np.nan
def med(x):return float(np.median(x)) if len(x) else np.nan
def spans(mask):return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
