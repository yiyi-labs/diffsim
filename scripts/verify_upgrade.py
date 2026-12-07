"""Independent DOP853 check of current-model modes, plus PDE spatial convergence."""
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from scipy.integrate import solve_ivp
from thermotwin import ROOT
from thermotwin.data import load_profile,metadata,dump
from thermotwin.training import load_checkpoint
from thermotwin.registry import release
from thermotwin.modal import thermal_modes,pde_bridge

torch.set_num_threads(4)
published=release(); rows=[]
for seed in [11,22,33]:
    model,_=load_checkpoint('structured',seed,published.get('experiment_id'))
    for pid in metadata('splits')['validation']:
        u,_=load_profile(pid)
        for index in [0,len(u)//2]:
            with torch.no_grad():
                v=torch.tensor(u[index]); A,_=model.matrices(v); C,*_=model.coefficients(v)
            A=A.double().numpy(); C=C.double().numpy(); result=thermal_modes(A,C)
            initial=np.array(result['perturbations_c']).T
            reference=solve_ivp(lambda t,x:(A@x.reshape(4,4)).ravel(),[0,600],initial.ravel(),
                                t_eval=result['time_s'],method='DOP853',rtol=2e-12,atol=2e-13)
            reference=reference.y.T.reshape(-1,4,4).transpose(0,2,1)
            error=float(np.max(np.abs(reference-result['responses_c'])))
            assert error<1e-7
            rows.append({'seed':seed,'profile':pid,'index':index,'dop853_error_c':error,
                         'reconstruction_error':result['reconstruction_error'],
                         'orthogonality_error':result['orthogonality_error']})
bridge=pde_bridge(); grids=bridge['grids']
orders=[float(np.log(grids[i]['max_error_c']/grids[i+1]['max_error_c'])/np.log(grids[i]['dx']/grids[i+1]['dx'])) for i in [0,1]]
assert min(orders)>1.8
report={'passed':True,'release':published,'cases':len(rows),'worst_dop853_error_c':max(r['dop853_error_c'] for r in rows),
        'pde_grids':[{'nodes':g['nodes'],'dx':g['dx'],'max_error_c':g['max_error_c']} for g in grids],
        'spatial_orders':orders,'rows':rows}
dump(ROOT/'artifacts/upgrade_validation.json',report)
print(json.dumps({k:v for k,v in report.items() if k not in ['rows','release']}))
