import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch,numpy as np
from thermotwin import ROOT
from thermotwin.data import metadata,load_profile,dump
from thermotwin.models import rollout
from thermotwin.training import load_checkpoint
torch.set_num_threads(4);seeds={}
for seed in [11,22,33]:
    m,_=load_checkpoint('structured',seed);errors=[]
    for pid in metadata('splits')['validation']:
        u,y=load_profile(pid);errors.append(np.abs(rollout(m,u,y[0])-y))
    seeds[str(seed)]=np.quantile(np.concatenate(errors),.95,axis=0).tolist()
dump(ROOT/'artifacts/monitoring_calibration.json',{'seeds':seeds,'threshold':'validation absolute residual P95','duration_s':30,'scope':'demonstration residual anomaly; not a validated fault classifier'})
print(seeds)
