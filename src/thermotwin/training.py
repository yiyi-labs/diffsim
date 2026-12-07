"""Bounded, recoverable training with complete validation profile selection."""
import argparse, json, time, random, subprocess
import numpy as np
import torch
import yaml
from . import ROOT
from .data import metadata, load_profile, dump, sha256
from .models import create_model, rollout

def atomic_checkpoint(value,path):
    temporary=path.with_suffix('.tmp')
    torch.save(value,temporary)
    temporary.replace(path)

def batch(profiles,rng,B,W):
    xs=[]; ys=[]
    valid=[p for p in profiles if len(p[0])>W]
    for _ in range(B):
        u,y=valid[int(rng.integers(len(valid)))]; k=int(rng.integers(len(u)-W))
        xs.append(u[k:k+W]); ys.append(y[k:k+W+1])
    return torch.tensor(np.array(xs)),torch.tensor(np.array(ys))

def validate(model,ids):
    scores=[]
    model.eval()
    for pid in ids:
        u,y=load_profile(pid); p=rollout(model,u,y[0])
        scores.append(float(np.abs(p-y).mean()) if np.isfinite(p).all() else 1e12)
    model.train(); return float(np.mean(scores))

def train(name,seed,cfg,resume=False):
    torch.set_num_threads(cfg['threads']); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng=np.random.default_rng(seed); split=metadata('splits')
    profiles=[load_profile(k) for k in split['train']]
    model=create_model(name,cfg) if 'width' in cfg else create_model(name)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'])
    scale=torch.tensor(metadata('normalization')['target_std'])
    run_id=cfg.get('experiment_id')
    base=ROOT/'artifacts/experiments'/run_id if run_id else ROOT/'artifacts'
    directory=base/'checkpoints'; directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'{name}_{seed}.pt'; latest=directory/f'{name}_{seed}_latest.pt'
    best=float('inf'); start_epoch=0; stale=0; history=[]; elapsed_before=0.; start=time.perf_counter()
    if resume:
        if not latest.exists(): raise FileNotFoundError(f'No recovery checkpoint: {latest}')
        s=torch.load(latest,weights_only=False); model.load_state_dict(s['state_dict']); optimizer.load_state_dict(s['optimizer'])
        if 'config' in s and (s['config']!=cfg or s['model']!=name or s['seed']!=seed):
            raise ValueError('Recovery configuration differs from the saved run')
        start_epoch=s['epoch']+1; best=s['best']; history=s['history']; rng.bit_generator.state=s['rng_state']; torch.set_rng_state(s['torch_rng'])
        running_best=float('inf')
        for record in history:
            if 'validation_macro_mae' in record:
                if record['validation_macro_mae']<running_best: running_best=record['validation_macro_mae']; stale=0
                else: stale+=cfg['validation_every']
        elapsed_before=s.get('elapsed_s',history[-1]['elapsed_s'] if history else 0.)
        if stale>=cfg['patience']: return path
    print(json.dumps({'event':'start','model':name,'seed':seed,'parameters':sum(p.numel() for p in model.parameters())}),flush=True)
    for epoch in range(start_epoch,cfg['epochs']):
        model.train(); losses=[]
        # Larger windows late in training expose longer thermal time scales.
        W=cfg['window'] if epoch<cfg['epochs']*2//3 else cfg['window']*2
        for _ in range(cfg['steps_per_epoch']):
            u,y=batch(profiles,rng,cfg['batch_size'],W)
            optimizer.zero_grad(); pred=model(u,y[:,0]); error=(pred-y[:,1:])/scale
            loss=torch.nn.functional.huber_loss(error,torch.zeros_like(error),delta=.1) if cfg.get('loss')=='huber' else error.square().mean()
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite training loss: {name}/{seed}/{epoch}')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip']); optimizer.step()
            losses.append(float(loss.detach()))
        record={'epoch':epoch,'loss':float(np.mean(losses)),'window':W,'elapsed_s':elapsed_before+time.perf_counter()-start}
        if epoch%cfg['validation_every']==0 or epoch==cfg['epochs']-1:
            value=validate(model,split['validation']); record['validation_macro_mae']=value
            if value<best:
                best=value; stale=0
                checkpoint={'state_dict':model.state_dict(),'model':name,'seed':seed,'epoch':epoch,'validation_macro_mae':value,
                            'config':cfg,'data_sha256':metadata('data_manifest')['sha256'],'splits':split,'normalization':metadata('normalization'),
                            'training_seconds':elapsed_before+time.perf_counter()-start,'torch':torch.__version__,'device':'cpu',
                            'code_commit':subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() or 'uncommitted',
                            'code_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'src/thermotwin').glob('*.py')},
                            'parameters':sum(p.numel() for p in model.parameters())}
                atomic_checkpoint(checkpoint,path)
            else: stale+=cfg['validation_every']
        history.append(record)
        atomic_checkpoint({'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'best':best,'history':history,'rng_state':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
                           'config':cfg,'model':name,'seed':seed,'stale':stale,'elapsed_s':elapsed_before+time.perf_counter()-start},latest)
        dump(base/f'training/{name}_{seed}.json',history)
        print(json.dumps({'model':name,'seed':seed,**record}),flush=True)
        if stale>=cfg['patience']: break
    return path

def load_checkpoint(name,seed=11,experiment_id=None):
    base=ROOT/'artifacts/experiments'/experiment_id if experiment_id else ROOT/'artifacts'
    path=base/f'checkpoints/{name}_{seed}.pt'
    s=torch.load(path,map_location='cpu',weights_only=False)
    model=create_model(s['model'],s.get('config')); model.load_state_dict(s['state_dict']); model.eval()
    return model,s

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--model',default='all'); parser.add_argument('--seed',type=int); parser.add_argument('--config',default='configs/training.yaml'); parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(); cfg=yaml.safe_load((ROOT/args.config).read_text())
    for name in cfg['models'] if args.model=='all' else [args.model]:
        for seed in cfg['seeds'] if args.seed is None else [args.seed]: train(name,seed,cfg,args.resume)
