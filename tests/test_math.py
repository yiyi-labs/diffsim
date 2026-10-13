import numpy as np
import torch
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from thermotwin.models import ThermalModel, affine_scan, rollout, explain
from thermotwin.physics import affine_step, single_node, heat_pde

NORM={'mean':[0.]*10,'std':[100.]*10}

def test_singular_and_scalar():
    np.testing.assert_allclose(affine_step(np.zeros((2,2)),np.array([1.,2.]),np.array([3.,4.]),2),[5,8])
    for t in [0,.5,20,100]:
        actual=affine_step(np.array([[-.05]]),np.array([2.5]),np.array([25.]),t)
        np.testing.assert_allclose(actual,single_node(t),rtol=1e-12)

def test_conservation_reference_and_lyapunov():
    torch.manual_seed(3); m=ThermalModel(norm=NORM).double(); u=torch.tensor([20.,25.,30.,50.,1000.,-10.,80.],dtype=torch.float64)
    C,g,gb,p=m.coefficients(u); assert torch.all(C>0) and torch.all(g>=0) and torch.all(gb>=0) and torch.all(p>=0)
    A,b=m.matrices(u); a=A.detach().numpy(); bn=b.detach().numpy(); c=C.detach().numpy()
    np.testing.assert_allclose(c[:,None]*a,(c[:,None]*a).T,atol=1e-14)
    T=np.array([40,50,60,70.]); info=explain(m,u.numpy(),T)
    assert abs(info['internal_balance_residual'])<1e-12 and info['contribution_residual']<1e-12
    f,q=m.transitions(u,10.)
    ref=solve_ivp(lambda t,x:a@x+bn,[0,10],T,rtol=1e-11,atol=1e-12).y[:,-1]
    np.testing.assert_allclose((f@torch.tensor(T)+q).detach(),ref,rtol=1e-9)
    e=np.array([1,-3,2,4.]); e1=f.detach().numpy()@e
    assert (c*e1**2).sum() <= (c*e**2).sum()
    K=np.array([[1.,-1.],[-1.,1.]])
    np.testing.assert_allclose(expm(-K*10)@np.ones(2),np.ones(2),atol=1e-12)

def test_gradient_and_alignment():
    torch.manual_seed(2); m=ThermalModel(norm=NORM).double()
    u=torch.randn(2,5,7,dtype=torch.float64); initial=torch.tensor([[20.]*4,[30.]*4],dtype=torch.float64)
    loss=m(u,initial).sum(); loss.backward(); actual=m.log_capacity.grad[0].item()
    eps=1e-5
    with torch.no_grad():
        m.log_capacity[0]+=eps; plus=m(u,initial).sum().item()
        m.log_capacity[0]-=2*eps; minus=m(u,initial).sum().item(); m.log_capacity[0]+=eps
    np.testing.assert_allclose(actual,(plus-minus)/(2*eps),rtol=1e-4,atol=1e-7)
    f,q=m.transitions(u); state=initial; rows=[]
    for k in range(5): state=(f[:,k]@state.unsqueeze(-1)).squeeze(-1)+q[:,k]; rows.append(state)
    torch.testing.assert_close(m(u,initial),torch.stack(rows,1),rtol=1e-12,atol=1e-12)

def test_continuous_chunks():
    m=ThermalModel(norm=NORM).double(); u=np.tile([20,25,30,40,1000,0,30.],(100,1)); initial=np.ones(4)*40
    np.testing.assert_allclose(rollout(m,u,initial,7),rollout(m,u,initial,100),rtol=1e-12)

def test_pde_boundaries_energy_convergence():
    errs=[]
    for n,dt in [(65,.04),(129,.02),(257,.01)]:
        a=heat_pde(n=n,dt=dt); t=np.array(a['temperature']); E=np.array(a['energy'])
        np.testing.assert_allclose(t[:,[0,-1]],20,atol=1e-12)
        assert np.max(t)<=np.max(t[0])+1e-10 and np.min(t)>=20-1e-10
        assert np.max(np.diff(E))<1e-10; errs.append(a['max_error_c'])
    assert errs[2]<errs[1]<errs[0]

def test_electrical_thermal_energy_balance():
    from thermotwin.physics import electrothermal
    for feedback in [True,False]:
        result=electrothermal(feedback=feedback)
        assert result['energy_balance_error_j']<1e-4
        assert min(result['resistance_ohm'])>0
