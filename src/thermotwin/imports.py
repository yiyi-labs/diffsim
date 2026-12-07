"""Independent local prediction datasets. Never calls training preparation."""
import csv
import hashlib
import io
import json
import uuid
import numpy as np
from . import ROOT, INPUTS, STATES, DT
from .data import dump

MAX_BYTES=50*1024*1024
MAX_ROWS=250000
MAX_PROFILES=100
CACHE=ROOT/'.cache/imports'


def import_csv(raw):
    if len(raw)>MAX_BYTES: raise ValueError('文件超过 50 MB，请拆分后上传。')
    try: text=raw.decode('utf-8-sig')
    except UnicodeDecodeError: raise ValueError('请将文件另存为 UTF-8 CSV。')
    reader=csv.reader(io.StringIO(text,newline=''),strict=True)
    try: headers=next(reader)
    except StopIteration: raise ValueError('文件为空。')
    if len(headers)!=len(set(headers)): raise ValueError('表头包含重复列名。')
    missing=[k for k in INPUTS if k not in headers]
    if missing: raise ValueError('缺少输入列：'+', '.join(missing))
    groups={}; count=0
    for row in reader:
        if not row: continue
        count+=1
        if count>MAX_ROWS: raise ValueError('超过 25 万行，请拆分后上传。')
        if len(row)!=len(headers): raise ValueError(f'第 {reader.line_num} 行列数与表头不一致。')
        d=dict(zip(headers,row)); key=d.get('profile_id','1').strip()
        if not key: raise ValueError(f'第 {reader.line_num} 行 profile_id 为空。')
        if key not in groups:
            if len(groups)>=MAX_PROFILES: raise ValueError('超过 100 个工况，请拆分后上传。')
            groups[key]={'u':[],'y':[],'t':[]}
        def number(column,optional=False):
            value=d.get(column,'').strip()
            if optional and not value: return np.nan
            try: v=float(value)
            except ValueError: raise ValueError(f'第 {reader.line_num} 行 {column} 不是有效数值。')
            if not np.isfinite(v) or abs(v)>np.finfo(np.float32).max:
                raise ValueError(f'第 {reader.line_num} 行 {column} 必须为有限数值。')
            return v
        g=groups[key]; g['u'].append([number(k) for k in INPUTS]); g['y'].append([number(k,True) for k in STATES])
        t=number('time_s') if 'time_s' in d else len(g['t'])*DT
        if g['t'] and not np.isclose(t-g['t'][-1],DT,rtol=0,atol=1e-6):
            raise ValueError(f'第 {reader.line_num} 行 time_s：工况 {key} 必须按 0.5 秒递增。')
        g['t'].append(t)
    if not groups: raise ValueError('CSV 没有数据行。')
    for key,g in groups.items():
        if len(g['u'])<2: raise ValueError(f'工况 {key} 至少需要两行数据。')
    dataset_id=uuid.uuid4().hex; directory=CACHE/dataset_id; directory.mkdir(parents=True)
    profiles=[]
    for i,(key,g) in enumerate(groups.items()):
        u=np.asarray(g['u'],dtype=np.float32); y=np.asarray(g['y'],dtype=np.float32)
        np.savez_compressed(directory/f'{i}.npz',u=u,y=y,time_s=np.array(g['t']))
        profiles.append({'key':key,'storage_index':i,'samples':len(u),'duration_s':(len(u)-1)*DT,
                         'initial_temperature':[float(v) if np.isfinite(v) else None for v in y[0]],
                         'observation_coverage':np.isfinite(y).mean(0).tolist(),'time_origin_s':g['t'][0]})
    summary={'dataset_id':dataset_id,'rows':count,'profiles':profiles,'dt_s':DT,'source_kind':'IMPORTED',
             'sha256':hashlib.sha256(raw).hexdigest(),'time_source':'provided' if 'time_s' in headers else 'nominal 0.5 s',
             'input_columns':INPUTS,'observation_columns':[k for k in STATES if k in headers],
             'ignored_columns':[k for k in headers if k not in INPUTS+STATES+['profile_id','time_s']]}
    (directory/'source.csv').write_bytes(raw); dump(directory/'manifest.json',summary)
    return summary


def imported_profile(dataset_id,key):
    if len(dataset_id)!=32 or any(c not in '0123456789abcdef' for c in dataset_id): raise ValueError('无效数据标识。')
    directory=CACHE/dataset_id
    try: meta=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    except FileNotFoundError: raise ValueError('导入数据不存在，请重新上传。')
    p=next((p for p in meta['profiles'] if p['key']==key),None)
    if p is None: raise ValueError('导入工况不存在。')
    with np.load(directory/f'{p["storage_index"]}.npz') as f: return f['u'],f['y'],p,meta


def observed_metrics(pred,truth):
    # t0 is an initial condition, not a prediction accuracy sample.
    a=np.abs(np.asarray(pred)[1:]-np.asarray(truth)[1:]); valid=np.isfinite(a)
    return {'coverage':valid.mean(0).tolist(),'counts':valid.sum(0).tolist(),
            **{key:[float(fn(a[valid[:,j],j])) if valid[:,j].any() else None for j in range(4)]
               for key,fn in [('mae',np.mean),('rmse',lambda v:np.sqrt(np.mean(v*v))),('p95',lambda v:np.quantile(v,.95))]},
            'initial_excluded':True}
