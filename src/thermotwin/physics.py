"""Independent FP64 teaching and diagnostic operators."""
import numpy as np
from scipy.linalg import expm, solve_banded
from scipy.integrate import solve_ivp

def affine_step(A,b,T,dt):
    n=len(T); M=np.zeros((n+1,n+1)); M[:n,:n]=A; M[:n,n]=b
    return (expm(dt*M)@np.r_[T,1.])[:n]

def single_node(t,C=20.,g=1.,P=30.,ambient=20.,initial=25.):
    equilibrium=ambient+P/g
    return equilibrium+(initial-equilibrium)*np.exp(-g*np.asarray(t)/C)

def solver_lab(dt=5.,duration=120.,C=20.,g=1.,P=30.,initial=25.):
    count=max(1,int(np.ceil(duration/dt))); times=np.minimum(np.arange(count+1)*dt,duration)
    exact=single_node(times,C,g,P,20.,initial); eu=[initial]; rk=[initial]; ex=[initial]
    f=lambda T:(P-g*(T-20))/C
    for h in np.diff(times):
        y=eu[-1]; eu.append(y+h*f(y))
        y=rk[-1]; k1=f(y); k2=f(y+h*k1/2); k3=f(y+h*k2/2); k4=f(y+h*k3)
        rk.append(y+h*(k1+2*k2+2*k3+k4)/6)
        ex.append(affine_step(np.array([[-g/C]]),np.array([(P+g*20)/C]),np.array([ex[-1]]),h)[0])
    ref=solve_ivp(lambda t,y:f(y),(0,duration),[initial],t_eval=times,rtol=1e-11,atol=1e-12).y[0]
    return {'time':times.tolist(),'exact':exact.tolist(),'euler':eu,'rk4':rk,'exponential':ex,'reference':ref.tolist(),
            'errors':{k:float(np.max(np.abs(np.array(v)-exact))) for k,v in [('euler',eu),('rk4',rk),('exponential',ex),('reference',ref)]},'tau_s':C/g,'source_kind':'SYNTHETIC'}

def heat_pde(n=65,dt=.05,duration=2.,alpha=.05):
    x=np.linspace(0,1,n); dx=x[1]; count=int(np.ceil(duration/dt)); h=duration/count
    times=np.linspace(0,duration,count+1)
    exact=lambda t:30*np.exp(-alpha*np.pi**2*t)*np.sin(np.pi*x)+10*np.exp(-4*alpha*np.pi**2*t)*np.sin(2*np.pi*x)
    v=exact(0); v[[0,-1]]=0; history=[v.copy()]
    r=alpha*h/dx**2; band=np.zeros((3,n-2)); band[0,1:]=-r; band[1]=1+2*r; band[2,:-1]=-r
    for _ in range(count):
        v[1:-1]=solve_banded((1,1),band,v[1:-1]); history.append(v.copy())
    history=np.array(history); analytic=np.array([exact(t) for t in times])
    return {'x':x.tolist(),'time':times.tolist(),'temperature':(20+history).tolist(),'analytic_temperature':(20+analytic).tolist(),'analytic_final':(20+analytic[-1]).tolist(),
            'max_error_c':float(np.max(np.abs(history-analytic))),'energy':(dx*np.sum(history**2,axis=1)).tolist(),
            'mode1':(30*np.exp(-alpha*np.pi**2*times)).tolist(),'mode2':(10*np.exp(-4*alpha*np.pi**2*times)).tolist(),'source_kind':'SYNTHETIC'}

def electrothermal(voltage=12.,duration=200.,feedback=True):
    # Educational RL circuit, not identified PMSM parameters.
    L=.5; R0=2.; alpha=.0039; C=100.; g=1.; Ta=20.
    def rhs(t,y):
        current,T,_=y; R=R0*(1+alpha*(T-Ta)) if feedback else R0
        return [(voltage-R*current)/L,(R*current**2-g*(T-Ta))/C,voltage*current-g*(T-Ta)]
    times=np.linspace(0,duration,401)
    sol=solve_ivp(rhs,(0,duration),[0,Ta,0],method='Radau',t_eval=times,rtol=1e-8,atol=1e-10)
    if not sol.success: raise RuntimeError(sol.message)
    current,T,net_energy=sol.y; R=R0*(1+alpha*(T-Ta)) if feedback else np.full_like(T,R0)
    return {'time':times.tolist(),'current_a':current.tolist(),'temperature_c':T.tolist(),'resistance_ohm':R.tolist(),
            'joule_power_w':(R*current**2).tolist(),'energy_balance_error_j':float(np.max(np.abs(.5*L*current**2+C*(T-Ta)-net_energy))),
            'source_kind':'SYNTHETIC','parameters':{'L_H':L,'R0_ohm':R0,'alpha_per_K':alpha,'C_J_per_K':C,'g_W_per_K':g}}

def stability_lab(offset=5.,adiabatic=False):
    C=np.diag([2.,1.5,1.2,1.]); E=np.array([[1,-1,0,0],[0,1,-1,0],[0,0,1,-1.]])
    K=E.T@np.diag([.01,.02,.03])@E+np.diag(np.zeros(4) if adiabatic else [.005,.01,.01,.02])
    A=-np.linalg.solve(C,K); root=np.sqrt(np.diag(C)); eigen=np.linalg.eigvalsh(K/root[:,None]/root[None,:]); rate=max(0.,float(eigen[0]))
    t=np.linspace(0,1200,301); e0=np.full(4,offset); states=np.array([expm(A*s)@e0 for s in t]); V=np.einsum('ni,ij,nj->n',states,C,states)/2
    return {'time':t.tolist(),'difference_c':states.tolist(),'lyapunov':V.tolist(),'bound':(V[0]*np.exp(-2*rate*t)).tolist(),'rate_per_s':rate,'adiabatic':adiabatic,'source_kind':'SYNTHETIC'}
