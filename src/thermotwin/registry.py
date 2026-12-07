"""Published model identities. Experimental candidates are never auto-published."""
import json
from . import ROOT
from .training import load_checkpoint
from .data import sha256


def release():
    path=ROOT/'artifacts/release.json'
    if path.exists(): return json.loads(path.read_text())
    legacy=json.loads((ROOT/'artifacts/selected_model.json').read_text())
    return {**legacy,'experiment_id':None,'model_id':f'structured_{legacy["seed"]}','adopted':False}


def catalog():
    current=release(); entries=[{**current,'label':'结构保持 ODE · 当前模型','current':True}]
    results=json.loads((ROOT/'artifacts/evaluation.json').read_text())
    for name,label in [('lptn','经典热网络'),('gru','GRU'),('tnn','受控 TNN')]:
        runs=[r for r in results['runs'] if r['model']==name]
        if runs:
            r=min(runs,key=lambda r:r['validation_macro_mae'])
            entries.append({'model':name,'seed':r['seed'],'experiment_id':None,'model_id':f'{name}_{r["seed"]}',
                            'model_hash':r['model_hash'],'label':label,'current':False})
    return [{**entry,'id':entry['model_id']} for entry in entries]


def resolve(model_id=None,seed=None):
    if seed is not None and model_id is not None: raise ValueError('model_id 与旧 seed 参数不能同时指定。')
    if seed is not None:
        entry={'model':'structured','seed':seed,'experiment_id':None,'model_id':f'structured_{seed}'}
    else:
        entry=next((r for r in catalog() if r['model_id']==(model_id or release()['model_id'])),None)
        if entry is None: raise ValueError('模型未发布或不存在。')
    model,checkpoint=load_checkpoint(entry['model'],entry['seed'],entry['experiment_id'])
    base=ROOT/'artifacts/experiments'/entry['experiment_id'] if entry['experiment_id'] else ROOT/'artifacts'
    entry={**entry,'model_hash':sha256(base/f'checkpoints/{entry["model"]}_{entry["seed"]}.pt')}
    return model,checkpoint,entry


def published_results():
    result=json.loads((ROOT/'artifacts/evaluation.json').read_text(encoding='utf-8'))
    current=release(); result['release']=current
    if not current.get('adopted'): return result
    import numpy as np
    report=json.loads((ROOT/'artifacts/experiments/search_report.json').read_text())
    legacy=[r for r in result['runs'] if r['model'] in ['lptn','gru','tnn','hold']]
    prior=[{**r,'model':'structured_baseline'} for r in result['runs'] if r['model']=='structured']
    result['runs']=legacy+prior+report['test_runs']+report['matched_fixed_runs']
    result['summary']=[]
    for name in dict.fromkeys(r['model'] for r in result['runs']):
        rows=[r for r in result['runs'] if r['model']==name]; values=[np.mean(r['macro']['mae']) for r in rows]
        result['summary'].append({'model':name,'seeds':len(rows),'macro_mae_mean':float(np.mean(values)),
                                  'macro_mae_std':float(np.std(values)),
                                  'macro_p95_mean':float(np.mean([r['macro']['p95'] for r in rows]))})
    return result
