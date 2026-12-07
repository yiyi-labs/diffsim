"""Cross-check the actual trained models across held-out profiles and step sizes."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from scipy.linalg import expm
from thermotwin import ROOT
from thermotwin.data import load_profile, metadata
from thermotwin.models import rollout
from thermotwin.training import load_checkpoint
from thermotwin.integration import model_calculation
from thermotwin.registry import release

torch.set_num_threads(4)
rows=[]
published=release()
for seed in [11,22,33]:
    model,_=load_checkpoint('structured',seed,published.get('experiment_id'))
    for pid in metadata('splits')['test']:
        u,truth=load_profile(pid)
        prediction=rollout(model,u,truth[0])
        for index in [0,len(u)//2,len(u)-1]:
            for h in [.5,5,50,500]:
                r=model_calculation(model,u[index],prediction[index],h)
                F=np.array(r['F']);q=np.array(r['q']);initial=prediction[index].astype(float)
                # Production torch matrix exponential, with exactly the same frozen coefficients.
                M=np.zeros((5,5));M[:4,:4]=r['A'];M[:4,4]=r['b']
                E=torch.matrix_exp(torch.tensor(M,dtype=torch.float64)*h).numpy()
                local_torch=E[:4,:4]@initial+E[:4,4]
                half=expm(M*h/2)
                repeated=half@(half@np.r_[initial,1.])
                rows.append({'seed':seed,'profile':pid,'index':index,'h_s':h,
                             'dop853_difference_c':r['max_reference_error_c'],
                             'torch_scipy_difference_c':float(np.max(np.abs(local_torch-r['next_c']))),
                             'semigroup_difference_c':float(np.max(np.abs(repeated[:4]-r['next_c']))),
                             'euler_difference_c':max(r['errors_c']['euler']),
                             'rk4_difference_c':max(r['errors_c']['rk4'])})
worst={key:max(r[key] for r in rows) for key in rows[0] if key.endswith('_c')}
assert worst['dop853_difference_c']<1e-7, worst
assert worst['torch_scipy_difference_c']<1e-7, worst
assert worst['semigroup_difference_c']<1e-9, worst
out={'release':published,'scope':'3 published-configuration seeds × 10 held-out profiles × 3 states × 4 frozen-input step sizes',
     'cases':len(rows),'dtype':'FP64 integration of deployed FP32 coefficients',
     'h_s':[.5,5,50,500],'worst':worst,'passed':True,'rows':rows,
     'interpretation':'Local frozen-affine integration checks; do not establish predictive model accuracy. Large-step Euler/RK4 errors are expected.'}
(ROOT/'artifacts/integration_validation.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'cases':len(rows),'worst':worst,'passed':True}))
