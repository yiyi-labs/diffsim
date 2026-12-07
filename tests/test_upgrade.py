import csv
import io
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from scipy.linalg import expm
from thermotwin.modal import thermal_modes,pde_bridge
from thermotwin import imports,training
from thermotwin.models import ThermalModel,create_model
from thermotwin.server import app,sessions
from thermotwin.data import metadata,sha256
from thermotwin import ROOT,INPUTS,STATES


def csv_data(headers=None,rows=None):
    out=io.StringIO(); w=csv.writer(out)
    w.writerow(headers or ['profile_id','time_s']+INPUTS+STATES)
    w.writerows(rows or [['a',k*.5,20,25,30,40,1000,0,-30]+([30,31,32,33] if k==0 else ['',31,32,33]) for k in range(30)])
    return out.getvalue().encode('utf-8-sig')


def test_modes_reconstruct_and_decay_with_repeated_and_zero_eigenvalues():
    C=np.array([2,3,4,1.]); Q=np.linalg.qr(np.random.default_rng(1).normal(size=(4,4)))[0]
    A=-(Q*np.array([.01,.01,.02,.03]))@Q.T*np.sqrt(C)[None,:]/np.sqrt(C)[:,None]
    r=thermal_modes(A,C)
    assert r['reconstruction_error']<1e-14 and r['orthogonality_error']<1e-14 and r['exponential_error_c']<1e-12
    V=np.array(r['weighted_modes']); np.testing.assert_allclose(V[:,:2]@V[:,:2].T, (Q[:,:2]@Q[:,:2].T)/np.sqrt(C[:,None]*C[None,:]),atol=1e-12)
    L=np.diag([1,2,2,1])-np.diag(np.ones(3),1)-np.diag(np.ones(3),-1)
    z=thermal_modes(-.01*L,np.ones(4)); assert z['time_constants_s'][0] is None
    np.testing.assert_allclose(np.array(z['responses_c'])[:,0],np.full((121,4),5.),atol=1e-10)


def test_pde_bridge_spatial_convergence_energy_boundary():
    r=pde_bridge(); errors=[]
    for g in r['grids']:
        T=np.array(g['temperature_c']); np.testing.assert_allclose(T[:,[0,-1]],20.,atol=1e-12)
        assert np.max(np.diff(g['energy']))<=1e-10
        errors.append(g['max_error_c'])
    assert errors[0]/errors[1]>2.5 and errors[1]/errors[2]>2.5
    assert abs(r['grids'][-1]['numerical_modes'][0][0]-30)<1e-10


def test_import_isolation_partial_observations_and_no_target_leak(tmp_path,monkeypatch):
    monkeypatch.setattr(imports,'CACHE',tmp_path)
    paths=[ROOT/f'data/manifests/{n}.json' for n in ['splits','normalization']]; hashes=list(map(sha256,paths))
    client=TestClient(app); d=client.post('/api/datasets',content=csv_data()).json()
    assert d['profiles'][0]['observation_coverage'][0]==1/30
    req={'dataset_id':d['dataset_id'],'profile_key':'a'}
    r=client.post('/api/sessions',json=req); assert r.status_code==200,r.text
    session=r.json(); sid=session['session_id']; assert session['metrics']['mae'][0] is None
    original=session['timeline']['prediction']; path=tmp_path/d['dataset_id']/'0.npz'
    with np.load(path) as f: u,y,t=f['u'],f['y'],f['time_s']
    y[1:]=500; np.savez(path,u=u,y=y,time_s=t)
    second=client.post('/api/sessions',json=req).json(); assert original==second['timeline']['prediction']
    assert 'model_hash' in client.get(f'/api/sessions/{sid}/export').text
    assert hashes==list(map(sha256,paths))
    for s in [sid,second['session_id']]: sessions.pop(s,None)


def test_import_errors_and_manual_initial(tmp_path,monkeypatch):
    monkeypatch.setattr(imports,'CACHE',tmp_path)
    with pytest.raises(ValueError,match='重复'): imports.import_csv(csv_data(['ambient','ambient'],[[1,2]]))
    rows=[['a',0,20,25,30,40,1000,0,30],['a',1,20,25,30,40,1000,0,30]]
    with pytest.raises(ValueError,match='0.5'): imports.import_csv(csv_data(['profile_id','time_s']+INPUTS,rows))
    rows[1][1]=.5; rows.extend([['b',0,20,25,30,40,1000,0,30],['b',.5,20,25,30,40,1000,0,30]])
    d=imports.import_csv(csv_data(['profile_id','time_s']+INPUTS,rows)); assert len(d['profiles'])==2
    client=TestClient(app); req={'dataset_id':d['dataset_id'],'profile_key':'b'}
    assert client.post('/api/sessions',json=req).status_code==422
    req['initial_temperature']=[25,25,25,25]
    r=client.post('/api/sessions',json=req); assert r.status_code==200,r.text
    sid=r.json()['session_id']; assert client.post(f'/api/sessions/{sid}/observer').status_code==422
    assert client.post(f'/api/sessions/{sid}/modes',json={'index':0}).status_code==200
    sessions.pop(sid,None)
    monkeypatch.setattr(imports,'MAX_ROWS',1)
    with pytest.raises(ValueError,match='万行'): imports.import_csv(csv_data())
    monkeypatch.setattr(imports,'MAX_BYTES',1)
    with pytest.raises(ValueError,match='50 MB'): imports.import_csv(csv_data())


@pytest.mark.parametrize('width',[16,32,64])
def test_width_checkpoint_roundtrip(tmp_path,monkeypatch,width):
    model=create_model('structured',{'width':width}); path=tmp_path/'artifacts/experiments/demo/checkpoints';path.mkdir(parents=True)
    torch.save({'model':'structured','config':{'width':width},'state_dict':model.state_dict()},path/'structured_11.pt')
    monkeypatch.setattr(training,'ROOT',tmp_path)
    restored,_=training.load_checkpoint('structured',11,'demo')
    u=torch.tensor([[20,25,30,40,1000,0,30.]])
    for a,b in zip(model.matrices(u),restored.matrices(u)): torch.testing.assert_close(a,b,rtol=0,atol=0)
