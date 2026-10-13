import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from thermotwin.models import create_model,rollout
from thermotwin.data import load_profile,metadata,dump
from thermotwin import ROOT
torch.set_num_threads(4)
u,y=load_profile(metadata('splits')['train'][0]); results=[]
for name in ['lptn','structured','structured_euler','gru','tnn']:
    model=create_model(name); x=torch.tensor(u[:256]).unsqueeze(0).expand(16,-1,-1); init=torch.tensor(y[0]).unsqueeze(0).expand(16,-1)
    t=time.perf_counter(); out=model(x,init); out.square().mean().backward(); training=time.perf_counter()-t
    t=time.perf_counter(); pred=rollout(model,u[:4096],y[0]); inference=time.perf_counter()-t
    row={'model':name,'forward_backward_s':training,'rollout_4096_s':inference}; results.append(row); print(row,flush=True)
dump(ROOT/'artifacts/benchmark.json',results)
