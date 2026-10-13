import argparse, time
import numpy as np
import torch
from . import ROOT, STATES, DT
from .data import load_profile, metadata, dump, sha256
from .training import load_checkpoint
from .models import rollout

def metrics(pred,true):
    finite=bool(np.isfinite(pred).all())
    if not finite: return {'failed':True,'reason':'nonfinite prediction'}
    error=pred-true; absolute=np.abs(error)
    # Peak time = first sample within 0.1 C of global maximum (plateau rule).
    peak=lambda a:np.array([np.flatnonzero(a[:,j]>=a[:,j].max()-.1)[0]*DT for j in range(4)])
    return {'failed':bool(np.max(absolute)>1000),'mae':absolute.mean(0).tolist(),
            'rmse':np.sqrt((error**2).mean(0)).tolist(),'p95':np.quantile(absolute,.95,axis=0).tolist(),
            'max':absolute.max(0).tolist(),'peak_magnitude_error':np.abs(pred.max(0)-true.max(0)).tolist(),
            'peak_time_error_s':np.abs(peak(pred)-peak(true)).tolist(),
            'last_quarter_bias':error[len(error)*3//4:].mean(0).tolist(),'samples':len(true),'duration_s':(len(true)-1)*DT}

def evaluate():
    torch.set_num_threads(4); split=metadata('splits'); rows=[]
    paths=sorted((ROOT/'artifacts/checkpoints').glob('*.pt'))
    runs=[('hold',0)]+[(p.stem.rsplit('_',1)[0],int(p.stem.rsplit('_',1)[1])) for p in paths if not p.stem.endswith('_latest')]
    for name,seed in runs:
        model,s=(None,{}) if name=='hold' else load_checkpoint(name,seed)
        per={}; preds=[]; truths=[]; timings=[]
        for pid in split['test']:
            u,y=load_profile(pid); start=time.perf_counter()
            p=np.repeat(y[:1],len(y),axis=0) if model is None else rollout(model,u,y[0])
            timings.append(time.perf_counter()-start); per[str(pid)]=metrics(p,y)
            preds.append(p); truths.append(y)
            directory=ROOT/'artifacts/predictions'; directory.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(directory/f'{name}_{seed}_{pid}.npz',prediction=p)
        good=[a for a in per.values() if 'mae' in a]
        row={'model':name,'seed':seed,'profiles':per,'failures':sum(a['failed'] for a in per.values()),
             'macro':{key:np.mean([a[key] for a in good],axis=0).tolist() for key in ['mae','rmse','p95','max','peak_magnitude_error','peak_time_error_s','last_quarter_bias']} if len(good)==len(per) else None,
             'pooled':metrics(np.concatenate(preds),np.concatenate(truths)),
             'cpu_rollout_s':sum(timings),'parameters':s.get('parameters',0),'training_seconds':s.get('training_seconds',0),
             'validation_macro_mae':s.get('validation_macro_mae'),'epoch':s.get('epoch'),
             'model_hash':None if model is None else sha256(ROOT/f'artifacts/checkpoints/{name}_{seed}.pt')}
        # Pooled peak timing across concatenated profiles is meaningless; only per-profile peaks are reported.
        for k in ['peak_time_error_s','peak_magnitude_error','last_quarter_bias','duration_s']: row['pooled'].pop(k,None)
        rows.append(row); print(name,seed,'macro MAE',np.mean(row['macro']['mae']) if row['macro'] else 'FAILED',flush=True)
    summary=[]
    for name in sorted(set(r['model'] for r in rows)):
        r=[r for r in rows if r['model']==name and r['macro'] is not None]
        values=[np.mean(v['macro']['mae']) for v in r]
        if r: summary.append({'model':name,'seeds':len(r),'macro_mae_mean':float(np.mean(values)),'macro_mae_std':float(np.std(values)),
                              'macro_p95_mean':float(np.mean([v['macro']['p95'] for v in r]))})
    result={'data_sha256':metadata('data_manifest')['sha256'],'split':split,'state_order':STATES,'protocol':'known four-node t0, full-profile open-loop, no resets',
            'peak_rule':'first point within 0.1 C of global maximum; report plateau ambiguity','runs':rows,'summary':summary}
    dump(ROOT/'artifacts/evaluation.json',result)
    candidates=[r for r in rows if r['model']=='structured']
    if candidates:
        chosen=min(candidates,key=lambda r:r['validation_macro_mae'])
        dump(ROOT/'artifacts/selected_model.json',{'model':'structured','seed':chosen['seed'],'selection':'validation macro MAE only','model_hash':chosen['model_hash']})
    return result

if __name__=='__main__': evaluate()
