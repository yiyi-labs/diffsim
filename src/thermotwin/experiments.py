"""Predeclared search; validation selects once, test gates one frozen candidate."""
import json
import time
from itertools import product
import numpy as np
import torch
import yaml
from . import ROOT
from .data import dump, metadata, load_profile, sha256
from .training import train, load_checkpoint
from .models import rollout
from .evaluation import metrics

BASE = ROOT / 'artifacts/experiments'
SEEDS = [11, 22, 33]


def config(width, window, loss):
    cfg = yaml.safe_load((ROOT/'configs/training.yaml').read_text())
    cfg.update(width=width, window=window, loss=loss,
               experiment_id=f'w{width}_t{window}_{loss}')
    return cfg


def path_for(experiment, seed, name='structured'):
    base = BASE/experiment if experiment else ROOT/'artifacts'
    return base/f'checkpoints/{name}_{seed}.pt'


def ensure_run(cfg, seed, name='structured'):
    experiment = cfg['experiment_id']
    path = path_for(experiment, seed, name)
    latest = path.with_stem(path.stem+'_latest')
    done = path.with_suffix('.complete.json')
    if not done.exists():
        train(name, seed, cfg, resume=latest.exists())
        dump(done, {'complete': True, 'sha256': sha256(path)})
    return path


def score(experiment, seed, split, name='structured'):
    cache = BASE/(experiment or 'baseline')/f'{name}_{seed}_{split}.json'
    path = path_for(experiment, seed, name)
    if cache.exists():
        result=json.loads(cache.read_text())
        if result['model_hash']==sha256(path): return result
    model, checkpoint = load_checkpoint(name, seed, experiment)
    rows = {}; seconds = 0.
    for pid in metadata('splits')[split]:
        u, y = load_profile(pid)
        start = time.perf_counter(); predicted = rollout(model, u, y[0]); seconds += time.perf_counter()-start
        rows[str(pid)] = metrics(predicted, y)
    result = {'experiment_id': experiment, 'model': name, 'seed': seed, 'profiles': rows,
              'model_hash': sha256(path), 'parameters': checkpoint['parameters'],
              'training_seconds': checkpoint['training_seconds'], 'cpu_rollout_s': seconds,
              'validation_macro_mae': checkpoint['validation_macro_mae'], 'epoch': checkpoint['epoch'],
              'failures': sum(x['failed'] for x in rows.values())}
    if result['failures']: raise RuntimeError('Nonfinite or divergent prediction in '+str(path))
    result['macro'] = {k:np.mean([x[k] for x in rows.values()],axis=0).tolist()
                       for k in ['mae','rmse','p95','max','last_quarter_bias','peak_magnitude_error','peak_time_error_s']}
    dump(cache, result)
    return result


def aggregate(rows):
    return {'mae':float(np.mean([r['macro']['mae'] for r in rows])),
            'pm_mae':float(np.mean([r['macro']['mae'][0] for r in rows])),
            'p95':float(np.mean([r['macro']['p95'] for r in rows])),
            'worst_profile_mae':float(np.mean([max(np.mean(p['mae']) for p in r['profiles'].values()) for r in rows])),
            'cpu_rollout_s':float(np.mean([r['cpu_rollout_s'] for r in rows]))}


def gate(candidate, baseline, timing=False):
    checks={'mae_3_percent':candidate['mae']<=baseline['mae']*.97}
    checks.update({k:candidate[k]<=baseline[k] for k in ['pm_mae','p95','worst_profile_mae']})
    if timing: checks['inference_2x']=candidate['cpu_rollout_s']<=baseline['cpu_rollout_s']*2
    return {'passed':all(checks.values()),'checks':checks,'candidate':candidate,'baseline':baseline}


def pick(rows):
    best=min(r['mae'] for r in rows)
    tied=[r for r in rows if r['mae']<=best*1.01]
    return min(tied,key=lambda r:(r['parameters'],r['training_seconds'],r['mae']))


def search():
    torch.set_num_threads(4); BASE.mkdir(parents=True,exist_ok=True)
    report_path=BASE/'search_report.json'
    if report_path.exists() and json.loads(report_path.read_text()).get('complete'):
        print('Search already complete; frozen results retained.',flush=True); return
    configs=[config(*x) for x in product([16,32,64],[512,1024],['mse','huber'])]
    protocol={'configs':configs,'seeds':SEEDS,'selection':'validation only; 1% tie favours size then training cost',
              'gate':'3% macro MAE; PM/P95/worst profile nonworsening; test inference <=2x',
              'data_sha256':metadata('data_manifest')['sha256'],'splits':metadata('splits')}
    dump(BASE/'protocol.json',protocol)
    results=[]
    for cfg in configs:
        baseline=cfg['width']==32 and cfg['window']==512 and cfg['loss']=='mse'
        exp=None if baseline else cfg['experiment_id']
        if not baseline: ensure_run(cfg,11)
        row=score(exp,11,'validation')
        results.append({'config':cfg,'experiment_id':exp,**aggregate([row]),
                        'parameters':row['parameters'],'training_seconds':row['training_seconds']})
        dump(BASE/'screening.json',results)
        print('SCREEN',cfg['experiment_id'],results[-1]['mae'],flush=True)
    first=pick(results); second=pick([r for r in results if r is not first]); finalists=[]
    for r in [first,second]:
        for seed in SEEDS[1:]:
            if r['experiment_id']: ensure_run(r['config'],seed)
        full=[score(r['experiment_id'],seed,'validation') for seed in SEEDS]
        finalists.append({**r,**aggregate(full),'runs':full})
    chosen=pick(finalists)
    baseline_validation=[score(None,s,'validation') for s in SEEDS]
    validation_gate=gate(aggregate(chosen['runs']),aggregate(baseline_validation))
    # Attribution: revert each changed factor independently, never tune from test.
    ablations=[]
    for factor,base in [('width',32),('window',512),('loss','mse')]:
        if chosen['config'][factor]==base: continue
        values={k:chosen['config'][k] for k in ['width','window','loss']}; values[factor]=base
        cfg=config(**values); exp=cfg['experiment_id']
        if values=={'width':32,'window':512,'loss':'mse'}: exp=None
        for seed in SEEDS:
            if exp: ensure_run(cfg,seed)
        ablations.append({'reverted':factor,'config':cfg,'metrics':aggregate([score(exp,s,'validation') for s in SEEDS])})
    report={'screening':results,'finalists':finalists,'chosen':chosen,'validation_gate':validation_gate,
            'factor_reversions':ablations,'test_gate':None,'adopted':False}
    dump(BASE/'frozen_candidate.json',{'experiment_id':chosen['experiment_id'],'config':chosen['config'],
                                     'validation_gate':validation_gate,'selection_complete':True})
    if validation_gate['passed']:
        # Only this frozen candidate is allowed to read test in this search.
        baseline_test=[score(None,s,'test') for s in SEEDS]
        candidate_test=[score(chosen['experiment_id'],s,'test') for s in SEEDS]
        report['test_gate']=gate(aggregate(candidate_test),aggregate(baseline_test),timing=True)
        report['test_runs']=candidate_test
        report['adopted']=report['test_gate']['passed']
        if report['adopted']:
            cfg={**chosen['config'],'experiment_id':chosen['config']['experiment_id']+'_fixed'}
            for seed in SEEDS: ensure_run(cfg,seed,'fixed_conductance')
            report['matched_fixed_runs']=[score(cfg['experiment_id'],s,'test','fixed_conductance') for s in SEEDS]
    exp=chosen['experiment_id'] if report['adopted'] else None
    seeds=chosen['runs'] if report['adopted'] else baseline_validation
    selected=min(seeds,key=lambda r:r['validation_macro_mae'])
    release={'model':'structured','seed':selected['seed'],'experiment_id':exp,
             'model_id':f'{exp or "structured"}_{selected["seed"]}',
             'model_hash':selected['model_hash'],'adopted':report['adopted'],
             'selection':'validation selected; single frozen test gate','data_sha256':protocol['data_sha256']}
    report['release']=release; report['complete']=True; dump(report_path,report)
    # Publish only after every artifact needed by the current-model interface exists.
    dump(ROOT/'artifacts/release.json',release)
    print('RELEASE',json.dumps(release),flush=True)


if __name__=='__main__': search()
