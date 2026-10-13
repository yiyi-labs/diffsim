"""Half-profile label-budget experiment with statistics refit on that subset only."""
import sys,time,json,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
import yaml
from thermotwin import ROOT
from thermotwin.data import metadata,load_profile,features,dump,sha256
from thermotwin.models import ThermalModel
from thermotwin.training import batch,validate

torch.set_num_threads(4);cfg=yaml.safe_load((ROOT/'configs/training.yaml').read_text());split=metadata('splits')
ids=split['train'][:len(split['train'])//2];profiles=[load_profile(pid) for pid in ids]
x=np.concatenate([features(u.astype(float)) for u,y in profiles]); y=np.concatenate([y for u,y in profiles])
norm={'mean':x.mean(0).tolist(),'std':np.maximum(x.std(0),1e-6).tolist(),'target_std':y.std(0).tolist()}
dump(ROOT/'artifacts/reduced_data_protocol.json',{'train_profiles':ids,'normalization':norm,'validation':split['validation'],'test':split['test'],'selection':'first half of seed-30 frozen shuffled training IDs; no test-dependent choice'})
for seed in cfg['seeds']:
    torch.manual_seed(seed);rng=np.random.default_rng(seed);model=ThermalModel(norm=norm)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate']);scale=torch.tensor(norm['target_std']);best=float('inf');stale=0;history=[];started=time.perf_counter()
    for epoch in range(cfg['epochs']):
        W=cfg['window'] if epoch<cfg['epochs']*2//3 else cfg['window']*2;losses=[]
        for _ in range(cfg['steps_per_epoch']):
            u,y=batch(profiles,rng,cfg['batch_size'],W);optimizer.zero_grad();pred=model(u,y[:,0]);loss=((pred-y[:,1:])/scale).square().mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite reduced-data training')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip']);optimizer.step();losses.append(float(loss.detach()))
        row={'epoch':epoch,'loss':float(np.mean(losses)),'window':W,'elapsed_s':time.perf_counter()-started}
        if epoch%cfg['validation_every']==0 or epoch==cfg['epochs']-1:
            value=validate(model,split['validation']);row['validation_macro_mae']=value
            if value<best:
                best=value;stale=0
                torch.save({'state_dict':model.state_dict(),'model':'structured_reduced','seed':seed,'epoch':epoch,'validation_macro_mae':value,'config':cfg,
                            'data_sha256':metadata('data_manifest')['sha256'],'splits':{**split,'train':ids},'normalization':norm,
                            'training_seconds':time.perf_counter()-started,'parameters':sum(p.numel() for p in model.parameters()),'torch':torch.__version__,'device':'cpu',
                            'code_commit':'uncommitted','code_sha256':sha256(__file__)},ROOT/f'artifacts/checkpoints/structured_reduced_{seed}.pt')
            else:stale+=cfg['validation_every']
        history.append(row);dump(ROOT/f'artifacts/training/structured_reduced_{seed}.json',history)
        print(json.dumps({'seed':seed,**row}),flush=True)
        if stale>=cfg['patience']:break
