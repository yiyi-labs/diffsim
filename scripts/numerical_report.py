import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from scipy.linalg import expm
from thermotwin.physics import heat_pde,solver_lab,stability_lab,affine_step
from thermotwin.data import dump
from thermotwin import ROOT

spatial=[]
for n in [65,129,257]:
    x=np.linspace(0,1,n); dx=x[1]; t=2.; alpha=.05
    v=sum(a*np.exp(-alpha*4*np.sin(k*np.pi*dx/2)**2/dx**2*t)*np.sin(k*np.pi*x) for k,a in [(1,30),(2,10)])
    exact=sum(a*np.exp(-alpha*(k*np.pi)**2*t)*np.sin(k*np.pi*x) for k,a in [(1,30),(2,10)])
    spatial.append({'grid':n,'semidiscrete_error_c':float(np.max(np.abs(v-exact)))})
temporal=[]
for dt in [.1,.05,.025]:
    p=heat_pde(n=257,dt=dt); x=np.array(p['x']); dx=x[1]; t=2.; alpha=.05
    semi=sum(a*np.exp(-alpha*4*np.sin(k*np.pi*dx/2)**2/dx**2*t)*np.sin(k*np.pi*x) for k,a in [(1,30),(2,10)])
    temporal.append({'dt':dt,'error_vs_semidiscrete_c':float(np.max(np.abs(np.array(p['temperature'][-1])-20-semi)))})
report={'ode':{str(dt):solver_lab(dt=dt)['errors'] for dt in [1,5,20,50]},'pde_spatial':spatial,'pde_temporal':temporal,
        'pde_joint':[{'n':n,'dt':dt,'max_error_c':heat_pde(n=n,dt=dt)['max_error_c']} for n,dt in [(65,.04),(129,.02),(257,.01)]],
        'stability':{'rate':stability_lab()['rate_per_s'],'max_bound_violation':float(np.max(np.array(stability_lab()['lyapunov'])-stability_lab()['bound']))},
        'adiabatic_constant_mode_change':float(np.ptp(stability_lab(adiabatic=True)['lyapunov']))}
assert spatial[2]['semidiscrete_error_c']<spatial[1]['semidiscrete_error_c']<spatial[0]['semidiscrete_error_c']
assert temporal[2]['error_vs_semidiscrete_c']<temporal[1]['error_vs_semidiscrete_c']<temporal[0]['error_vs_semidiscrete_c']
dump(ROOT/'artifacts/numerical_validation.json',report);print(json.dumps(report,indent=2))
