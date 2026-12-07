import numpy as np
from scipy.linalg import expm
from thermotwin.observability import sampled_information


def test_uncoupled_hidden_pm_cannot_be_reconstructed():
    A = -np.diag([.01,.02,.03,.04])
    r = sampled_information(A,[1,2,3])
    np.testing.assert_allclose(r['pm_initial_std_c'],5,atol=1e-12)
    assert r['numerical_rank']==3
    r = sampled_information(A,[])
    assert r['numerical_rank']==0 and r['final_pm_initial_std_c']==5


def test_information_matches_stacked_measurements_and_bayes_conditioning():
    A = np.array([[-.012,.005,.002,.001],[.005,-.02,.003,.004],
                  [.002,.003,-.025,.006],[.001,.004,.006,-.03]])
    r = sampled_information(A,[1,3],horizon_s=120)
    O = np.vstack([expm(A*t)[[1,3]] for t in range(10,121,10)])
    np.testing.assert_allclose(r['information_matrix'],O.T@O,atol=1e-13)
    # Independent Gaussian conditioning via the observation-space covariance.
    P0=25*np.eye(4)
    posterior=P0-P0@O.T@np.linalg.solve(O@P0@O.T+np.eye(len(O)),O@P0)
    np.testing.assert_allclose(r['final_pm_initial_std_c'],np.sqrt(posterior[0,0]),atol=1e-12)
    assert np.max(np.diff(r['pm_initial_std_c']))<=1e-12
    full=sampled_information(A,[1,2,3],horizon_s=120)
    assert full['final_pm_initial_std_c']<r['final_pm_initial_std_c']<5


def test_initial_perturbation_response_matches_independent_integration():
    from scipy.integrate import solve_ivp
    A=np.full((4,4),.003); np.fill_diagonal(A,-.02)
    r=sampled_information(A,[1],horizon_s=100)
    independent=solve_ivp(lambda t,x:A@x,[0,100],[5,0,0,0],t_eval=r['time_s'],rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(r['pm_perturbation_response_c'],independent.y.T,atol=2e-11)


def test_api_uses_current_inputs_only_and_rejects_invalid_measurements():
    from fastapi.testclient import TestClient
    from thermotwin.server import app,sessions
    client=TestClient(app)
    study=client.get('/api/study').json()
    assert study['rows']==sum(s['rows'] for s in study['splits'].values())
    assert sum(s['profiles'] for s in study['splits'].values())==69
    sid=client.post('/api/sessions',json={'profile_id':21}).json()['session_id']
    url=f'/api/sessions/{sid}/observability'; body={'index':100,'sensors':[1,3],'horizon_s':60}
    before=client.post(url,json=body).json()
    sessions[sid]['truth'][:]=1e9
    sessions[sid]['u'][101:]=1e9
    after=client.post(url,json=body).json()
    assert before==after and after['measured_truth_used'] is False
    assert client.post(url,json={**body,'sensors':[0]}).status_code==422
    assert client.post(url,json={**body,'index':10**9}).status_code==422
    assert client.post(url,json={**body,'horizon_s':0}).status_code==422
    del sessions[sid]
