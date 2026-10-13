import numpy as np
import torch
from thermotwin.models import ThermalModel,TNNModel,GRUModel,FixedConductanceModel,rollout,affine_scan
from thermotwin.physics import stability_lab

N={'mean':[0.]*10,'std':[100.]*10}

def test_integrator_ablation_identical_initial_parameters():
    torch.manual_seed(11); a=ThermalModel('structured',N)
    torch.manual_seed(11); b=ThermalModel('structured_euler',N)
    for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)

def test_future_last_input_unused():
    torch.set_num_threads(2)
    for model in [ThermalModel(norm=N),TNNModel(N),GRUModel(N)]:
        u=np.tile([20,25,50,80,1500,-10,80.],(40,1)); initial=np.ones(4)*35
        a=rollout(model,u,initial,chunk=10); u[-1]+=10000; b=rollout(model,u,initial,chunk=40)
        np.testing.assert_allclose(a,b,rtol=1e-5,atol=2e-4)
        np.testing.assert_allclose(a[0],initial)

def test_same_signal_composition_no_resampling():
    m=ThermalModel(norm=N).double(); u=torch.tensor(np.tile([20,25,50,80,1500,-10,80.],(8,1)),dtype=torch.float64)
    u[4:,1]+=5; initial=torch.ones(4,dtype=torch.float64)*40
    f,q=m.transitions(u); direct=initial.clone()
    for k in range(8):direct=f[k]@direct+q[k]
    combined=affine_scan(f[None],q[None],initial[None])[0,-1]
    torch.testing.assert_close(direct,combined,rtol=1e-12,atol=1e-12)

def test_stability_bound_and_adiabatic_exception():
    s=stability_lab(); assert np.max(np.array(s['lyapunov'])-s['bound'])<1e-10
    a=stability_lab(adiabatic=True);assert np.ptp(a['lyapunov'])<1e-9

def test_fixed_conductance_controls_only_conductance():
    torch.manual_seed(11); full=ThermalModel(norm=N)
    torch.manual_seed(11); fixed=FixedConductanceModel(norm=N)
    u=torch.randn(8,7)*100
    _,_,_,p=full.coefficients(u);_,g,gb,fp=fixed.coefficients(u)
    torch.testing.assert_close(p,fp,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(g,g[:1].expand_as(g));torch.testing.assert_close(gb,gb[:1].expand_as(gb))
