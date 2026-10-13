import numpy as np
import torch
from fastapi.testclient import TestClient
from thermotwin.data import metadata,load_profile,features
from thermotwin.server import app,sessions
from thermotwin.models import ThermalModel
from thermotwin.monitoring import observe

def test_splits_and_train_normalization():
    split=metadata('splits'); a,b,c=map(set,[split['train'],split['validation'],split['test']])
    assert not a&b and not a&c and not b&c and len(a|b|c)==69
    total=0; sums=np.zeros(10)
    for pid in a:
        u,y=load_profile(pid); x=features(u.astype(float)); total+=len(x); sums+=x.sum(0)
    np.testing.assert_allclose(sums/total,metadata('normalization')['mean'],rtol=1e-5,atol=1e-4)

def test_hidden_observation_no_leak_and_future_input_contract():
    client=TestClient(app); pid=metadata('splits')['test'][0]
    r=client.post('/api/sessions',json={'profile_id':pid,'visible':[False,True,True,True]})
    assert r.status_code==200; s=r.json(); sid=s['session_id']
    assert s['state']['observations'][0] is None and all(y[0] is None for y in s['timeline']['observations'])
    before=client.post(f'/api/sessions/{sid}/branches',json={'index':50,'horizon_s':5,'mode':'hold'}).json()
    sessions[sid]['u'][51:]+=10000
    after=client.post(f'/api/sessions/{sid}/branches',json={'index':50,'horizon_s':5,'mode':'hold'}).json()
    assert before['prediction']==after['prediction'] and after['truth'] is None
    assert client.post(f'/api/sessions/{sid}/control',json={'index':10**9}).status_code==422
    del sessions[sid]

def test_observer_mask_psd():
    torch.set_num_threads(2)
    m=ThermalModel(norm={'mean':[0.]*10,'std':[100.]*10}).double()
    u=np.tile([20,25,30,40,1000,0,30.],(100,1)); obs=np.full((100,4),40.); mask=np.zeros((100,4),bool); mask[::10,1:]=True
    a,v,_=observe(m,u,obs,mask,np.full(4,40.)); obs[:,0]=1e9; b,_,_=observe(m,u,obs,mask,np.full(4,40.))
    np.testing.assert_allclose(a,b); assert np.min(v)>=0

def test_course_endpoints():
    client=TestClient(app)
    for path in ['ode','pde','electrothermal','stability','startup']:
        r=client.get('/api/experiments/'+path);assert r.status_code==200
    assert client.get('/api/experiments/pde?n=100000').status_code==422
    assert client.get('/api/experiments/startup?inertia=0').status_code==422
    assert client.get('/api/experiments/startup?voltage=nan').status_code==422
