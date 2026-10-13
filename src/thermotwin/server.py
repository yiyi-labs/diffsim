"""Local-only API. Truth, allowed observations, and predictions are separate."""
from pathlib import Path
from typing import Literal
import json, uuid, time
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import ROOT, STATES, INPUTS, DT
from .data import metadata,load_profile,sha256,support_distance
from .models import rollout,explain
from .training import load_checkpoint
from .physics import solver_lab,heat_pde,electrothermal,stability_lab
from .monitoring import observe
from .startup import motor_startup

torch.set_num_threads(4)
app=FastAPI(title='ThermoTwin Lab',version='0.1.0')
sessions={}

class SessionRequest(BaseModel):
    profile_id:int
    seed:Literal[11,22,33]|None=None
    visible:list[bool]=Field(default_factory=lambda:[True]*4,min_length=4,max_length=4)
class ControlRequest(BaseModel):
    index:int=Field(ge=0)
    visible:list[bool]|None=Field(default=None,min_length=4,max_length=4)
class BranchRequest(BaseModel):
    index:int=Field(ge=0)
    mode:Literal['hold','recorded','coolant']='coolant'
    coolant_delta:float=Field(default=-5,ge=-20,le=20)
    horizon_s:float=Field(default=600,ge=.5,le=3600)
    threshold:float=Field(default=100,ge=20,le=200)

def choose_seed():
    selected=ROOT/'artifacts/selected_model.json'
    if selected.exists(): return json.loads(selected.read_text())['seed']
    candidates=[]
    for seed in [11,22,33]:
        path=ROOT/f'artifacts/checkpoints/structured_{seed}.pt'
        if path.exists():
            _,s=load_checkpoint('structured',seed); candidates.append((s['validation_macro_mae'],seed))
    if not candidates: raise HTTPException(503,'尚无已训练模型，请先运行训练入口。')
    return min(candidates)[1]

def get_session(sid):
    if sid not in sessions: raise HTTPException(404,'会话不存在，请重新加载工况。')
    return sessions[sid]

def state(sid,k):
    s=get_session(sid)
    if not 0<=k<len(s['u']): raise HTTPException(422,'时间索引超出记录范围。')
    visible=s['visible']; real=[float(v) if show else None for v,show in zip(s['truth'][k],visible)]
    pred=s['prediction'][k]
    calibration=ROOT/'artifacts/monitoring_calibration.json'
    thresholds=json.loads(calibration.read_text())['seeds'].get(str(s['seed'])) if calibration.exists() else None
    residual_alerts=[None]*4
    if thresholds is not None:
        window=np.abs(s['truth'][max(0,k-60):k+1]-s['prediction'][max(0,k-60):k+1])
        residual_alerts=[bool(k>=60 and np.all(window[:,j]>thresholds[j])) if visible[j] else None for j in range(4)]
    return {'session_id':sid,'scenario_id':'replay','profile_id':s['pid'],'sim_time_s':k*DT,'index':k,
            'model_id':f'structured_{s["seed"]}','model_hash':s['hash'],'source_kind':'MODEL',
            'inputs':dict(zip(INPUTS,s['u'][k].tolist())),'observation_mask':visible,
            'temperatures':pred.tolist(),'observations':real,
            'residuals':[float(a-b) if a is not None else None for a,b in zip(real,pred)],
            'persistent_residual_alerts':residual_alerts,'residual_threshold_c':thresholds,'residual_rule':'30 s consecutive exceedance of validation P95 absolute residual; visible observations only',
            'contributions':explain(s['model'],s['u'][k],pred),
            'uncertainty_kind':'ensemble_disagreement' if len(s['ensemble'])>1 else 'unavailable',
            'model_std':np.std(s['ensemble'][:,k],axis=0).tolist() if len(s['ensemble'])>1 else None,
            'support_distance':float(s['support'][k]),'support_status':'in_training_range' if s['support'][k]<=s['support_limit'] else 'unvalidated_extrapolation'}

@app.get('/api/health')
def health(): return {'status':'ok','service':'thermotwin','real_data':(ROOT/'data/manifests/data_manifest.json').exists(),'offline':True}

@app.get('/api/profiles')
def profiles():
    m=metadata('data_manifest'); splits=metadata('splits')
    return {'profiles':[{'id':int(k),'samples':v,'duration_s':(v-1)*DT,'split':next(p for p,ids in splits.items() if int(k) in ids)} for k,v in m['profile_lengths'].items()],
            'source':m['source'],'sha256':m['sha256'],'license':'CC BY-SA 4.0','state_order':STATES}

@app.get('/api/models')
def models():
    rows=[]
    for p in (ROOT/'artifacts/checkpoints').glob('*.pt'):
        if p.stem.endswith('_latest'):continue
        s=torch.load(p,map_location='cpu',weights_only=False)
        rows.append({'id':p.stem,'model':s['model'],'seed':s['seed'],'validation_mae':s['validation_macro_mae'],'epoch':s['epoch']})
    return rows

@app.post('/api/sessions')
def create_session(body:SessionRequest):
    if not (ROOT/f'data/processed/profile_{body.profile_id}.npz').exists(): raise HTTPException(404,'未知工况')
    if len(sessions)>=6: sessions.pop(next(iter(sessions)))
    seed=body.seed or choose_seed(); model,checkpoint=load_checkpoint('structured',seed)
    u,truth=load_profile(body.profile_id); started=time.perf_counter(); pred=rollout(model,u,truth[0]); ensemble=[pred]
    for other in [11,22,33]:
        if other!=seed and (ROOT/f'artifacts/checkpoints/structured_{other}.pt').exists():
            member,_=load_checkpoint('structured',other); ensemble.append(rollout(member,u,truth[0]))
    sid=uuid.uuid4().hex
    sessions[sid]={'pid':body.profile_id,'u':u,'truth':truth,'prediction':pred,'model':model,'seed':seed,'ensemble':np.array(ensemble),
                   'visible':body.visible,'hash':sha256(ROOT/f'artifacts/checkpoints/structured_{seed}.pt'),
                   'support':support_distance(u),'support_limit':metadata('normalization')['support_distance_p99']}
    return {'session_id':sid,'samples':len(u),'dt_s':DT,'inference_seconds':time.perf_counter()-started,
            'initial_state_permission':'all four measured temperatures at t0 only','state':state(sid,0),'timeline':timeline(sid)}

@app.get('/api/sessions/{sid}/timeline')
def timeline(sid:str):
    s=get_session(sid); indices=np.unique(np.r_[np.arange(0,len(s['u']),max(1,len(s['u'])//1600)),len(s['u'])-1])
    obs=[[float(v) if show else None for v,show in zip(row,s['visible'])] for row in s['truth'][indices]]
    return {'time_s':(indices*DT).tolist(),'prediction':s['prediction'][indices].tolist(),'observations':obs,
            'motor_speed_rpm':s['u'][indices,4].tolist(),'display_downsampled':True}

@app.post('/api/sessions/{sid}/control')
def control(sid:str,body:ControlRequest):
    s=get_session(sid)
    if body.visible is not None:s['visible']=body.visible
    return state(sid,body.index)

@app.post('/api/sessions/{sid}/branches')
def branches(sid:str,body:BranchRequest):
    s=get_session(sid); k=body.index
    if not 0<=k<len(s['u']): raise HTTPException(422,'时间索引超出范围')
    count=int(body.horizon_s/DT)+1; initial=s['prediction'][k]
    if body.mode=='recorded': future=s['u'][k:k+count].copy()
    else: future=np.repeat(s['u'][k:k+1],count,axis=0)
    if len(future)<2: raise HTTPException(422,'此处没有足够的后续输入')
    baseline=rollout(s['model'],future,initial); scenario=future.copy()
    if body.mode=='coolant': scenario[:,1]+=body.coolant_delta
    predicted=rollout(s['model'],scenario,initial)
    eps=.25; plus=scenario.copy(); minus=scenario.copy(); plus[:,1]+=eps; minus[:,1]-=eps
    sensitivity=(rollout(s['model'],plus,initial)[-1]-rollout(s['model'],minus,initial)[-1])/(2*eps)
    dist=support_distance(scenario); crossing=[]
    for j in range(4):
        hits=np.flatnonzero(predicted[:,j]>=body.threshold); crossing.append(float(hits[0]*DT) if len(hits) else None)
    ix=np.unique(np.r_[np.arange(0,len(future),max(1,len(future)//800)),len(future)-1])
    return {'scenario_id':uuid.uuid4().hex,'source_kind':'MODEL','mode':body.mode,'time_s':((k+ix)*DT).tolist(),
            'origin_time_s':k*DT,'coolant_delta_c':body.coolant_delta if body.mode=='coolant' else 0.,
            'baseline':baseline[ix].tolist(),'prediction':predicted[ix].tolist(),'delta_final_c':(predicted[-1]-baseline[-1]).tolist(),
            'sensitivity_c_per_c':sensitivity.tolist(),'crossing_after_s':crossing,'truth':None,
            'support_status':'unvalidated_extrapolation' if np.max(dist)>s['support_limit'] else 'in_training_range',
            'assumption':{'recorded':'已知输入条件下的离线预测','hold':'当前外部输入保持假设','coolant':'输入保持下的冷却液温度干预，非实机因果验证'}[body.mode]}

@app.post('/api/sessions/{sid}/observer')
def observer(sid:str):
    s=get_session(sid); mask=np.zeros_like(s['truth'],dtype=bool); mask[::20,1:]=True
    observations=np.where(mask,s['truth'],np.nan)
    diag=ROOT/'artifacts/diagnostics.json'; calibration=json.loads(diag.read_text()).get('observer_calibration') if diag.exists() else None
    qden=calibration['selected']['q_density'] if calibration else .001
    pred,var,innovation=observe(s['model'],s['u'],observations,mask,s['truth'][0],q_density=qden)
    ix=np.unique(np.r_[np.arange(0,len(pred),max(1,len(pred)//1200)),len(pred)-1])
    return {'time_s':(ix*DT).tolist(),'estimate':pred[ix].tolist(),'variance':var[ix].tolist(),
            'innovation':[[float(v) if np.isfinite(v) else None for v in row] for row in innovation[ix]],
            'mask':'pm never updated; stator nodes observed every 10 s; true four-node initial state',
            'noise_assumption':f'Q continuous density {qden} C²/s, R 1 C²; '+('process density selected on validation, measurement variance assumed' if calibration else 'predefined demonstration settings')+'; not calibrated confidence',
            'open_loop_mae':np.abs(s['prediction']-s['truth']).mean(0).tolist(),'observer_mae':np.abs(pred-s['truth']).mean(0).tolist()}

@app.get('/api/experiments/ode')
def ode(dt:float=5.,C:float=20.,g:float=1.,P:float=30.,initial:float=25.):
    if not (.1<=dt<=100 and 1<=C<=100 and .1<=g<=5 and 0<=P<=200 and 0<=initial<=150):raise HTTPException(422,'参数超出教学范围')
    return solver_lab(dt=dt,C=C,g=g,P=P,initial=initial)

@app.get('/api/experiments/stability')
def stability(offset:float=5.,adiabatic:bool=False):
    if not -20<=offset<=20:raise HTTPException(422,'初值扰动超出教学范围')
    return stability_lab(offset,adiabatic)

@app.get('/api/experiments/pde')
def pde(n:int=65,dt:float=.05,alpha:float=.05):
    if n not in [65,129,257] or not .005<=dt<=.5 or not .005<=alpha<=.2:raise HTTPException(422,'参数超出教学范围')
    return heat_pde(n=n,dt=dt,alpha=alpha)

@app.get('/api/experiments/electrothermal')
def circuit(voltage:float=12.):
    if not 1<=voltage<=30: raise HTTPException(422,'电压须在 1 到 30 V')
    return {'feedback':electrothermal(voltage=voltage),'fixed':electrothermal(voltage=voltage,feedback=False)}

@app.get('/api/experiments/startup')
def startup(voltage:float=24.,ramp_s:float=1.,inertia:float=.02,load:float=0.):
    try: return motor_startup(voltage,ramp_s,inertia,load)
    except ValueError as e: raise HTTPException(422,str(e))

@app.get('/api/results')
def results():
    path=ROOT/'artifacts/evaluation.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'runs':[],'summary':[],'status':'训练评估尚未冻结，暂无测试指标'}

@app.get('/api/diagnostics')
def diagnostics():
    path=ROOT/'artifacts/diagnostics.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'status':'pending'}

@app.get('/api/research')
def research():return {'title':'结构保持神经微分方程与可信干预','text':(ROOT/'docs/research_upgrade.md').read_text(encoding='utf-8')}

dist=ROOT/'frontend/dist'
if dist.exists(): app.mount('/',StaticFiles(directory=str(dist),html=True),name='frontend')
