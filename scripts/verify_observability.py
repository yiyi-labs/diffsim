"""Export a reproducible local sensor-information experiment, no retraining."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from scipy.integrate import solve_ivp
from thermotwin import ROOT
from thermotwin.data import load_profile,dump,sha256
from thermotwin.training import load_checkpoint
from thermotwin.observability import sensor_study,sampled_information

torch.set_num_threads(2)
model,_=load_checkpoint('structured',33)
u,_=load_profile(21); index=6062
with torch.no_grad():
    A,_=model.matrices(torch.tensor(u[index:index+1]))
A=A[0].double().numpy()
result=sensor_study(A,[1,2,3],600)
reference=solve_ivp(lambda t,x:A@x,[0,600],[5,0,0,0],t_eval=result['time_s'],rtol=1e-12,atol=1e-13,method='DOP853')
error=float(np.max(np.abs(reference.y.T-result['pm_perturbation_response_c'])))
result.update({'profile_id':21,'index':index,'origin_time_s':index*.5,'model_id':'structured_33',
               'model_hash':sha256(ROOT/'artifacts/checkpoints/structured_33.pt'),
               'independent_dop853_max_error_c':error,
               'uncoupled_pm_std_c':sampled_information(-np.diag([.01,.02,.03,.04]),[1,2,3])['final_pm_initial_std_c'],
               'measured_truth_used':False})
assert error<1e-9
assert np.max(np.diff(result['pm_initial_std_c']))<=1e-12
dump(ROOT/'artifacts/observability_validation.json',result)
print({'independent_error_c':error,'pm_initial_std_c':result['final_pm_initial_std_c'],'rank':result['numerical_rank'],
       'single_sensors':result['alternatives'][:3]})
