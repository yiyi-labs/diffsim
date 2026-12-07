import numpy as np
import torch
from fastapi.testclient import TestClient
from thermotwin.integration import affine_calculation, model_calculation
from thermotwin.models import ThermalModel


def test_step_scalar_and_singular_closed_form():
    for h in [.5, 5, 50, 500]:
        r = affine_calculation([[-.05]], [2.5], [25.], h)
        np.testing.assert_allclose(r['next_c'], [50-25*np.exp(-.05*h)], atol=2e-12)
        assert r['max_reference_error_c'] < 2e-10
    r = affine_calculation(np.zeros((4,4)), [1,2,3,4], [20]*4, 50)
    np.testing.assert_allclose(r['next_c'], [70,120,170,220], atol=1e-11)
    np.testing.assert_allclose(r['rk4_c'], r['next_c'], atol=1e-11)


def test_rk4_euler_order_and_deployed_transition():
    exact = lambda t: 50-25*np.exp(-.05*t)
    errors = []
    for h in [2., 1., .5]:
        r = affine_calculation([[-.05]], [2.5], [25.], h)
        errors.append([abs(r['euler_c'][0]-exact(h)), abs(r['rk4_c'][0]-exact(h))])
    # Local error orders: Euler O(h²), RK4 O(h⁵).
    ratios = np.array(errors[:-1])/np.array(errors[1:])
    assert np.all((ratios[:,0]>3.8)&(ratios[:,0]<4.1))
    assert np.all((ratios[:,1]>30)&(ratios[:,1]<33))
    torch.manual_seed(30)
    m = ThermalModel(norm={'mean':[0.]*10,'std':[100.]*10}).double()
    u = torch.tensor([20,25,30,50,1000,-10,80.], dtype=torch.float64)
    initial = np.array([40,50,60,70.])
    for h in [.5,5,50,500]:
        r = model_calculation(m,u,initial,h)
        F,q = m.transitions(u,h)
        np.testing.assert_allclose((F@torch.tensor(initial)+q).detach(), r['next_c'], atol=1e-10)
        np.testing.assert_allclose(np.sum(r['row_products'],axis=1)+r['q'],r['next_c'],atol=1e-12)
        assert r['max_reference_error_c'] < 1e-9


def test_calculation_api_no_future_truth_dependency():
    from thermotwin.server import app, sessions
    client = TestClient(app)
    created = client.post('/api/sessions',json={'profile_id':21}).json()
    sid = created['session_id']
    snap=created['state']['calculation']
    direct=client.post(f'/api/sessions/{sid}/calculation',json={'index':0,'h_s':.5}).json()
    assert snap['index']==0 and snap['h_s']==.5
    assert snap['next_c']==direct['next_c']
    payload = {'index':100,'h_s':50}
    before = client.post(f'/api/sessions/{sid}/calculation',json=payload).json()
    sessions[sid]['truth'][:]=9999
    sessions[sid]['u'][101:]=9999
    after = client.post(f'/api/sessions/{sid}/calculation',json=payload).json()
    assert before == after and not before['measured_truth_used']
    assert before['index']==100 and before['max_reference_error_c']<1e-8
    for bad in [{'index':-1},{'index':10**9},{'index':100,'h_s':-1}]:
        assert client.post(f'/api/sessions/{sid}/calculation',json=bad).status_code==422
    sessions.pop(sid)
