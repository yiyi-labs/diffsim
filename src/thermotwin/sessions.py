"""Prediction sessions share a single model, data source and initial state."""
import time
import uuid
import numpy as np
from fastapi import HTTPException
from . import INPUTS, DT
from .data import load_profile, metadata, support_distance
from .imports import imported_profile, observed_metrics
from .registry import resolve
from .models import rollout, explain
from .integration import model_calculation

sessions={}


def get_session(sid):
    if sid not in sessions: raise HTTPException(404,'会话已过期，请重新载入工况。')
    return sessions[sid]


def require_thermal(s):
    if not hasattr(s['model'],'matrices'): raise HTTPException(422,'该对照模型没有热网络系数；请使用当前正式模型进行方程分析。')


def state(sid,k):
    s=get_session(sid)
    if not 0<=k<len(s['u']): raise HTTPException(422,'时间索引超出范围。')
    pred=s['prediction'][k]; thermal=hasattr(s['model'],'matrices')
    real=[float(v) if show and np.isfinite(v) else None for v,show in zip(s['truth'][k],s['visible'])]
    return {'session_id':sid,'scenario_id':'replay','profile_id':s['pid'],'sim_time_s':k*DT,'index':k,
            'model_id':s['entry']['model_id'],'model_hash':s['hash'],'source_kind':'MODEL','data_source':s['data_source'],
            'inputs':dict(zip(INPUTS,s['u'][k].tolist())),'observation_mask':[v is not None for v in real],
            'temperatures':pred.tolist(),'observations':real,'residuals':[None if a is None else float(a-b) for a,b in zip(real,pred)],
            'contributions':explain(s['model'],s['u'][k],pred) if thermal else None,
            'calculation':{**model_calculation(s['model'],s['u'][k],pred,DT),'index':k} if thermal else None,
            'uncertainty_kind':'unavailable','model_std':None,
            'persistent_residual_alerts':[None]*4,'residual_threshold_c':None,
            'residual_rule':'No residual classifier calibrated for this published session; residuals shown numerically.',
            'support_distance':float(s['support'][k]),'support_status':'in_training_range' if s['support'][k]<=s['support_limit'] else 'unvalidated_extrapolation'}


def timeline(sid):
    s=get_session(sid); ix=np.unique(np.r_[np.arange(0,len(s['u']),max(1,len(s['u'])//1600)),len(s['u'])-1])
    obs=[[float(v) if show and np.isfinite(v) else None for v,show in zip(row,s['visible'])] for row in s['truth'][ix]]
    return {'time_s':(ix*DT).tolist(),'prediction':s['prediction'][ix].tolist(),'observations':obs,
            'motor_speed_rpm':s['u'][ix,4].tolist(),'display_downsampled':True}


def create_session(body):
    try:
        if body.dataset_id:
            if body.profile_id is not None: raise ValueError('内置工况与导入数据不能同时指定。')
            u,truth,profile,manifest=imported_profile(body.dataset_id,body.profile_key or '1')
            pid=profile['key']; source='IMPORTED'; origin=profile['time_origin_s']
        else:
            if body.profile_id not in [int(k) for k in metadata('data_manifest')['profile_lengths']]: raise ValueError('未知内置工况。')
            u,truth=load_profile(body.profile_id); pid=body.profile_id; source='KAGGLE'; origin=0.
        initial=truth[0].copy()
        if body.initial_temperature is not None:
            for i,v in enumerate(body.initial_temperature):
                if not np.isfinite(initial[i]) and v is not None: initial[i]=v
        if not np.isfinite(initial).all(): raise ValueError('请补齐四节点初始温度。')
        model,checkpoint,entry=resolve(body.model_id,body.seed)
    except (ValueError,FileNotFoundError) as e: raise HTTPException(422,str(e))
    started=time.perf_counter(); pred=rollout(model,u,initial); elapsed=time.perf_counter()-started
    if not np.isfinite(pred).all(): raise HTTPException(422,'模型在该输入下产生非有限结果，请核对单位与输入范围。')
    if len(sessions)>=6: sessions.pop(next(iter(sessions)))
    sid=uuid.uuid4().hex
    sessions[sid]={'pid':pid,'u':u,'truth':truth,'initial':initial,'prediction':pred,'model':model,'seed':entry['seed'],
                   'visible':body.visible,'entry':entry,'hash':entry['model_hash'],'data_source':source,
                   'dataset_id':body.dataset_id,'time_origin_s':origin,'support':support_distance(u),
                   'support_limit':metadata('normalization')['support_distance_p99']}
    return {'session_id':sid,'samples':len(u),'dt_s':DT,'inference_seconds':elapsed,'model_id':entry['model_id'],
            'data_source':source,'time_origin_s':origin,'observation_coverage':np.isfinite(truth).mean(0).tolist(),
            'initial_state_permission':'first-row observations; missing initial temperatures explicitly supplied',
            'metrics':observed_metrics(pred,truth),'thermal_analysis':hasattr(model,'matrices'),
            'state':state(sid,0),'timeline':timeline(sid)}
