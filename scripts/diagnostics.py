"""Predeclared robustness, parameter variability and frozen-operator diagnostics."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from scipy.integrate import solve_ivp
from thermotwin import ROOT,DT
from thermotwin.data import load_profile,metadata,dump
from thermotwin.models import rollout,explain
from thermotwin.training import load_checkpoint
from thermotwin.evaluation import metrics
from thermotwin.monitoring import observe

torch.set_num_threads(4)
split=metadata('splits'); norm=metadata('normalization'); report={'robustness':[],'parameter_variability':[],'frozen_numerics':[]}
for seed in [11,22,33]:
    model,_=load_checkpoint('structured',seed)
    rows={}; rng=np.random.default_rng(300)
    for pid in split['test']:
        u,y=load_profile(pid)
        perturb=rollout(model,u,y[0]+5.)
        noise=rng.normal(size=u.shape)*np.array(norm['std'][:7])*.02
        noisy=rollout(model,(u+noise).astype(np.float32),y[0])
        rows[str(pid)]={'initial_plus_5C':metrics(perturb,y),'input_noise_2pct':metrics(noisy,y)}
    report['robustness'].append({'seed':seed,'profiles':rows})
    u,y=load_profile(split['validation'][0]); report['parameter_variability'].append({'seed':seed,'at_validation_profile':split['validation'][0],'at_index':len(u)//2,**explain(model,u[len(u)//2],y[len(u)//2])})
    # FP64 independent reference at frozen validation operating point; no retraining.
    model=model.double(); inp=torch.tensor(u[len(u)//2],dtype=torch.float64); A,b=model.matrices(inp); A=A.detach().numpy(); b=b.detach().numpy(); T=y[len(u)//2].astype(float)
    ref=solve_ivp(lambda t,z:A@z+b,[0,600],T,method='DOP853',rtol=1e-12,atol=1e-12).y[:,-1]
    for dt in [.5,5.,50.]:
        F,q=model.transitions(inp,dt); f=F.detach().numpy(); q=q.detach().numpy(); ex=T.copy(); eu=T.copy(); rk=T.copy()
        rhs=lambda z:A@z+b
        for _ in range(round(600/dt)):
            ex=f@ex+q; eu=eu+dt*rhs(eu)
            k1=rhs(rk); k2=rhs(rk+dt*k1/2); k3=rhs(rk+dt*k2/2); k4=rhs(rk+dt*k3);rk=rk+dt*(k1+2*k2+2*k3+k4)/6
        report['frozen_numerics'].append({'seed':seed,'dt_s':dt,'exponential_max_error':float(np.max(np.abs(ex-ref))),'euler_max_error':float(np.max(np.abs(eu-ref))),'rk4_max_error':float(np.max(np.abs(rk-ref)))})
    print('diagnostics seed',seed,flush=True)
    dump(ROOT/'artifacts/diagnostics.json',report)

# Observer parameters selected on validation only; short grid predeclared here.
model,_=load_checkpoint('structured',11)
grid=[]
for qden in [.0001,.001,.01]:
    scores=[]
    for pid in split['validation']:
        u,y=load_profile(pid); mask=np.zeros_like(y,dtype=bool);mask[::20,1:]=True
        obs=np.where(mask,y,np.nan); pred,_,_=observe(model,u,obs,mask,y[0],q_density=qden,r_variance=1.)
        scores.append(float(np.abs(pred-y).mean()))
    grid.append({'q_density':qden,'r_variance':1.,'validation_macro_mae':float(np.mean(scores))})
    print('observer validation',grid[-1],flush=True)
chosen=min(grid,key=lambda r:r['validation_macro_mae']); report['observer_calibration']={'candidates':grid,'selected':chosen,'selection_seed':11,'note':'Validation-selected process density; measurement variance is assumed, not separately identifiable'}
obsrows={}
for pid in split['test']:
    u,y=load_profile(pid); mask=np.zeros_like(y,dtype=bool);mask[::20,1:]=True
    obs=np.where(mask,y,np.nan); pred,var,innov=observe(model,u,obs,mask,y[0],q_density=chosen['q_density'])
    obsrows[str(pid)]={'metrics':metrics(pred,y),'min_variance':float(var.min()),'pm_update_count':int(mask[:,0].sum())}
report['observer_test']={'seed':11,'profiles':obsrows,'observation':'stator only every 10 s; all temperatures known at t0'}
dump(ROOT/'artifacts/diagnostics.json',report)
