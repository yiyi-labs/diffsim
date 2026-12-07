"""Audited profile-level preparation. No temperature labels enter model features."""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from . import ROOT, INPUTS, STATES, DT

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def features(u):
    u=np.asarray(u)
    return np.concatenate([u, np.sum(u[...,5:7]**2,axis=-1,keepdims=True),
        np.sum(u[...,2:4]**2,axis=-1,keepdims=True),np.abs(u[...,4:5])],axis=-1)

KAGGLE_HANDLE = 'wkirgsn/electric-motor-temperature'


def locate_source(path=None):
    """Resolve measures_v2.csv reproducibly, in this order:
    1. an explicit path; 2. data/raw/measures_v2.csv (pinned by SHA256 in the
    manifest); 3. kagglehub.dataset_download(KAGGLE_HANDLE), which uses the
    user's own Kaggle credentials/cache if kagglehub is installed.
    Nothing is downloaded when a local copy exists."""
    for candidate in [path, ROOT / 'data/raw/measures_v2.csv']:
        if candidate and Path(candidate).exists(): return Path(candidate)
    try:
        import kagglehub
    except ImportError as e:
        raise FileNotFoundError('measures_v2.csv not found; pip install kagglehub or run scripts/fetch_sources.py') from e
    folder = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    hits = list(folder.rglob('measures_v2.csv'))
    if len(hits) != 1: raise FileNotFoundError(f'Unexpected Kaggle layout in {folder}')
    return hits[0]


def prepare(path):
    path=Path(path); frame=pd.read_csv(path)
    required=INPUTS+STATES+['profile_id']
    if not set(required)<=set(frame): raise ValueError('Missing required columns')
    if frame[required].isna().any().any():
        raise ValueError('Missing data require explicit causal segmentation; raw file left unchanged')
    if not np.isfinite(frame[required].to_numpy()).all(): raise ValueError('Nonfinite data')
    groups={int(k):g for k,g in frame.groupby('profile_id',sort=False)}
    ids=np.array(sorted(groups)); np.random.default_rng(30).shuffle(ids)
    n=len(ids); nval=max(1,round(n*.15)); ntest=nval
    split={'train':ids[:n-nval-ntest].tolist(),'validation':ids[n-nval-ntest:n-ntest].tolist(),'test':ids[n-ntest:].tolist()}
    target=ROOT/'data/processed'; target.mkdir(parents=True,exist_ok=True)
    for k,g in groups.items():
        np.savez(target/f'profile_{k}.npz',u=g[INPUTS].to_numpy(np.float32),y=g[STATES].to_numpy(np.float32))
    train=frame[frame.profile_id.isin(split['train'])]
    x=features(train[INPUTS].to_numpy(np.float64))
    mean=x.mean(0); std=x.std(0); std=np.maximum(std,1e-6)
    z=(x-mean)/std
    cov=np.cov(z,rowvar=False)+.01*np.eye(z.shape[1]); inv=np.linalg.inv(cov)
    distances=np.sqrt(np.maximum(0,np.einsum('bi,ij,bj->b',z,inv,z)))
    norm={'mean':mean.tolist(),'std':std.tolist(),'target_std':train[STATES].std().to_list(),
          'inverse_covariance':inv.tolist(),'support_distance_p99':float(np.quantile(distances,.99))}
    source='https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature'
    meta={'source':source,'imported_utc':datetime.now(timezone.utc).isoformat(),'sha256':sha256(path),
          'rows':len(frame),'columns':frame.columns.tolist(),'profile_lengths':{str(k):len(g) for k,g in groups.items()},
          'missing':frame.isna().sum().to_dict(),'input_order':INPUTS,'state_order':STATES,'dt_s':DT,
          'time_source':'nominal 2 Hz from official dataset; no timestamp column',
          'rules':['original within-profile order retained','no duplicate removal','no interpolation','negative currents retained','reject missing rather than impute labels'],
          'units':{'temperature':'degC','current':'A','voltage':'V','speed':'rpm','time':'s'},
          'license':'CC BY-SA 4.0; official dataset version 3, verified in official_metadata.json',
          'ranges':{c:[float(frame[c].min()),float(frame[c].max())] for c in INPUTS+STATES}}
    for name,obj in [('data_manifest',meta),('splits',split),('normalization',norm)]: dump(ROOT/f'data/manifests/{name}.json',obj)
    (ROOT/'docs/data_audit.md').write_text('# 实测数据审计\n\n'+f'来源：{source}\n\nSHA256：`{meta["sha256"]}`\n\n实际 {len(frame):,} 行，{n} 个 profile；无缺失。未删负电流或重复记录。时间依据官方 2 Hz 重建。\n\n完整元数据、长度和划分见 data/manifests。划分按 seed=30 随机完整 profile；不按模型结果调整。\n',encoding='utf-8')
    return meta

def load_profile(pid):
    with np.load(ROOT/f'data/processed/profile_{int(pid)}.npz') as a: return a['u'],a['y']

def metadata(name): return json.loads((ROOT/f'data/manifests/{name}.json').read_text(encoding='utf-8'))

def support_distance(u):
    n=metadata('normalization'); z=(features(np.asarray(u))-n['mean'])/n['std']
    return np.sqrt(np.maximum(0,np.einsum('...i,ij,...j->...',z,n['inverse_covariance'],z)))
