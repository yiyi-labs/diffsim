"""Local-only API. Truth, allowed observations, and predictions are separate."""
from typing import Literal
import json, uuid
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
import csv, io
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat
from . import ROOT, STATES, INPUTS, DT
from .data import metadata,support_distance
from .models import rollout
from .physics import solver_lab,heat_pde,electrothermal,stability_lab
from .monitoring import observe
from .startup import motor_startup
from .observability import sensor_study
from .study import study_evidence
from .integration import model_calculation

torch.set_num_threads(4)
app=FastAPI(title='ThermoTwin Lab',version='0.1.0')
from .sessions import sessions, get_session, state, timeline, create_session, require_thermal
from .imports import import_csv, MAX_BYTES, observed_metrics
from .registry import catalog, release, published_results
from .modal import thermal_modes, pde_bridge

class SessionRequest(BaseModel):
    profile_id:int|None=None
    dataset_id:str|None=None
    profile_key:str|None=None
    model_id:str|None=None
    initial_temperature:list[FiniteFloat|None]|None=Field(default=None,min_length=4,max_length=4)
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

class ObservabilityRequest(BaseModel):
    index:int=Field(ge=0)
    sensors:list[Literal[1,2,3]]=Field(default_factory=lambda:[1,2,3],max_length=3)
    horizon_s:float=Field(default=600,ge=60,le=1800,allow_inf_nan=False)

class CalculationRequest(BaseModel):
    index:int=Field(ge=0)
    h_s:Literal[0.5,5,50,500]=0.5

@app.get('/api/health')
def health(): return {'status':'ok','service':'thermotwin','real_data':(ROOT/'data/manifests/data_manifest.json').exists(),'offline':True}

@app.get('/api/study')
def study(): return study_evidence()

@app.get('/api/profiles')
def profiles():
    m=metadata('data_manifest'); splits=metadata('splits')
    return {'profiles':[{'id':int(k),'samples':v,'duration_s':(v-1)*DT,'split':next(p for p,ids in splits.items() if int(k) in ids)} for k,v in m['profile_lengths'].items()],
            'source':m['source'],'sha256':m['sha256'],'license':'CC BY-SA 4.0','state_order':STATES}

@app.get('/api/models')
def models(): return catalog()

@app.get('/api/release')
def current_release(): return release()

@app.post('/api/sessions')
def session_endpoint(body:SessionRequest): return create_session(body)

@app.get('/api/sessions/{sid}/timeline')
def timeline_endpoint(sid:str): return timeline(sid)

@app.post('/api/sessions/{sid}/control')
def control(sid:str,body:ControlRequest):
    s=get_session(sid)
    if body.visible is not None:s['visible']=body.visible
    return state(sid,body.index)

@app.post('/api/sessions/{sid}/branches')
def branches(sid:str,body:BranchRequest):
    s=get_session(sid); require_thermal(s); k=body.index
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

@app.post('/api/sessions/{sid}/calculation')
def calculation(sid:str,body:CalculationRequest):
    s=get_session(sid); require_thermal(s)
    if body.index>=len(s['u']): raise HTTPException(422,'时间索引超出记录范围。')
    result=model_calculation(s['model'],s['u'][body.index],s['prediction'][body.index],body.h_s)
    result.update({'index':body.index,'origin_time_s':body.index*DT,'profile_id':s['pid'],
                   'model_hash':s['hash'],'measured_truth_used':False})
    return result

@app.post('/api/sessions/{sid}/observer')
def observer(sid:str):
    s=get_session(sid); require_thermal(s)
    mask=np.zeros_like(s['truth'],dtype=bool); mask[::20,1:]=True
    mask &= np.isfinite(s['truth'])
    if not mask[1:].any(): raise HTTPException(422,'此工况缺少可用的后续定子观测。')
    observations=np.where(mask,s['truth'],np.nan)
    diag=ROOT/'artifacts/diagnostics.json'; calibration=json.loads(diag.read_text()).get('observer_calibration') if diag.exists() and s['entry'].get('experiment_id') is None else None
    qden=calibration['selected']['q_density'] if calibration else .001
    pred,var,innovation=observe(s['model'],s['u'],observations,mask,s['initial'],q_density=qden)
    ix=np.unique(np.r_[np.arange(0,len(pred),max(1,len(pred)//1200)),len(pred)-1])
    return {'time_s':(ix*DT).tolist(),'estimate':pred[ix].tolist(),'variance':var[ix].tolist(),
            'innovation':[[float(v) if np.isfinite(v) else None for v in row] for row in innovation[ix]],
            'mask':'pm never updated; available stator nodes observed every 10 s; same supplied initial state',
            'noise_assumption':f'Q continuous density {qden} C²/s, R 1 C²; '+('process density selected on validation, measurement variance assumed' if calibration else 'predefined demonstration settings')+'; not calibrated confidence',
            'open_loop_mae':observed_metrics(s['prediction'],s['truth'])['mae'],'observer_mae':observed_metrics(pred,s['truth'])['mae']}

@app.post('/api/sessions/{sid}/observability')
def observability(sid:str,body:ObservabilityRequest):
    s=get_session(sid); require_thermal(s)
    if body.index>=len(s['u']): raise HTTPException(422,'时间索引超出记录范围。')
    with torch.no_grad():
        A,_=s['model'].matrices(torch.tensor(s['u'][body.index:body.index+1],dtype=next(s['model'].parameters()).dtype))
    result=sensor_study(A[0].double().numpy(),body.sensors,body.horizon_s)
    result.update({'profile_id':s['pid'],'origin_time_s':body.index*DT,'model_id':s['entry']['model_id'],
                   'model_hash':s['hash'],'source_kind':'MODEL','measured_truth_used':False})
    return result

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
    return published_results()

@app.get('/api/pipeline')
def pipeline():
    path=ROOT/'artifacts/inverse/pipeline.json'
    if not path.exists(): raise HTTPException(404,'反问题流水线尚未运行：python scripts/inverse_pipeline.py')
    return Response(path.read_bytes(),media_type='application/json')

@app.get('/api/diagnostics')
def diagnostics():
    path=ROOT/'artifacts/diagnostics.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'status':'pending'}

@app.get('/api/research')
def research():return {'title':'结构保持神经微分方程与可信干预','text':(ROOT/'docs/research_upgrade.md').read_text(encoding='utf-8')}

@app.post('/api/datasets')
async def upload_dataset(request:Request):
    chunks=[]; size=0
    async for chunk in request.stream():
        size+=len(chunk)
        if size>MAX_BYTES: raise HTTPException(413,'文件超过 50 MB，请拆分后上传。')
        chunks.append(chunk)
    try: return import_csv(b''.join(chunks))
    except (ValueError,csv.Error) as e: raise HTTPException(422,str(e))

@app.get('/api/datasets/template')
def template():
    columns=['profile_id','time_s']+INPUTS+STATES
    rows=[['demo',k*.5,20,25,30,40,1000,0,30]+([30,30,30,30] if k==0 else ['']*4) for k in range(21)]
    output=io.StringIO(); writer=csv.writer(output); writer.writerow(columns); writer.writerows(rows)
    return Response('\ufeff'+output.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="thermotwin-template.csv"'})

@app.get('/api/sessions/{sid}/export')
def export_session(sid:str):
    s=get_session(sid); out=io.StringIO(); writer=csv.writer(out)
    writer.writerow(['profile_id','time_s','source_time_s','model_id','model_hash']+[f'{n}_{suffix}' for n in STATES for suffix in ['prediction','observation','error']])
    for k,(pred,truth) in enumerate(zip(s['prediction'],s['truth'])):
        values=[]
        for a,b in zip(pred,truth): values.extend([float(a),float(b) if np.isfinite(b) else '',float(a-b) if np.isfinite(b) else ''])
        writer.writerow([s['pid'],k*DT,s['time_origin_s']+k*DT,s['entry']['model_id'],s['hash']]+values)
    return Response('\ufeff'+out.getvalue(),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="prediction-{sid}.csv"'})

@app.post('/api/sessions/{sid}/modes')
def modes(sid:str,body:ObservabilityRequest):
    s=get_session(sid); require_thermal(s)
    if body.index>=len(s['u']): raise HTTPException(422,'时间索引超出记录范围。')
    with torch.no_grad():
        u=torch.tensor(s['u'][body.index],dtype=next(s['model'].parameters()).dtype)
        A,_=s['model'].matrices(u); C,*_=s['model'].coefficients(u)
    result=thermal_modes(A.double().numpy(),C.double().numpy(),body.horizon_s,body.sensors)
    return {**result,'index':body.index,'origin_time_s':body.index*DT,'profile_id':s['pid'],
            'model_id':s['entry']['model_id'],'model_hash':s['hash'],'measured_truth_used':False}

@app.get('/api/experiments/bridge')
def bridge(alpha:float=.05):
    if not .005<=alpha<=.2: raise HTTPException(422,'参数超出教学范围。')
    return pde_bridge(alpha)

dist=ROOT/'frontend/dist'
if dist.exists(): app.mount('/',StaticFiles(directory=str(dist),html=True),name='frontend')
