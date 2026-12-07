import json,time,statistics,argparse
from pathlib import Path
import requests
p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18765);args=p.parse_args()
root=Path(__file__).resolve().parents[1];s=requests.Session();s.trust_env=False;base=f'http://127.0.0.1:{args.port}/api'
def get(path):
    r=s.get(base+path,timeout=30);r.raise_for_status();return r.json()
def post(path,data):
    r=s.post(base+path,json=data,timeout=60);r.raise_for_status();return r.json()
assert get('/health')['service']=='thermotwin'
start=time.perf_counter();session=post('/sessions',{'profile_id':21});load=time.perf_counter()-start;sid=session['session_id']
times=[]
for k in range(20):
    t=time.perf_counter();state=post(f'/sessions/{sid}/control',{'index':k*100,'visible':[False,True,True,True]});times.append(time.perf_counter()-t)
    assert state['observations'][0] is None and state['residuals'][0] is None
    assert state['calculation']['index']==state['index']
    assert state['calculation']['max_reference_error_c']<1e-7
timeline=get(f'/sessions/{sid}/timeline');assert all(row[0] is None for row in timeline['observations'])
t=time.perf_counter();branch=post(f'/sessions/{sid}/branches',{'index':1000,'mode':'coolant','horizon_s':600,'coolant_delta':-5});bt=time.perf_counter()-t
assert branch['truth'] is None and len(branch['prediction'])>10
for kind in ['ode','pde','electrothermal','stability','startup']:get('/experiments/'+kind)
result={'profile_load_seconds':load,'control_median_ms':statistics.median(times)*1000,'control_max_ms':max(times)*1000,'branch_600s_ms':bt*1000,
        'sample_state':state,'branch_final_delta_c':branch['delta_final_c'],'health':'passed','all_teaching_endpoints':'passed','hidden_observation_contract':'passed'}
(root/'artifacts/api_smoke.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='sample_state'},indent=2))
