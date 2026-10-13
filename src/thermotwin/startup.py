"""Synthetic armature-equivalent motor: electrical, mechanical and thermal ODEs.

Classical motor equations follow University of Michigan CTMS. Parameters below
are teaching assumptions, not estimates for the Kaggle PMSM. All SI units.
"""
import numpy as np
from scipy.integrate import solve_ivp

PARAMETERS = dict(L=.05, R0=2., alpha=.0039, K=.1, J=.02, b=.002, C=50., g=.6, Ta=20.)


def startup_rhs(voltage=24., ramp_s=1., inertia=.02, load=.0, feedback=True):
    p={**PARAMETERS, 'J':inertia, 'b':PARAMETERS['b']+load}
    def applied(t):
        return voltage if ramp_s==0 else voltage*min(t/ramp_s,1.)
    def rhs(t,y):
        i,w,T,_,_=y
        R=p['R0']*(1+p['alpha']*(T-p['Ta'])) if feedback else p['R0']
        v=applied(t)
        return np.array([(v-R*i-p['K']*w)/p['L'],
                         (p['K']*i-p['b']*w)/p['J'],
                         (R*i*i-p['g']*(T-p['Ta']))/p['C'],
                         v*i-p['b']*w*w-p['g']*(T-p['Ta']),w])
    return rhs,applied,p


def motor_startup(voltage=24.,ramp_s=1.,inertia=.02,load=0.,feedback=True,method='Radau'):
    if not (0<=voltage<=48 and 0<=ramp_s<=10 and .005<=inertia<=.1 and 0<=load<=.02):
        raise ValueError('启动参数超出教学范围')
    rhs,applied,p=startup_rhs(voltage,ramp_s,inertia,load,feedback)
    # Solve across the ramp breakpoint explicitly; no step straddles its kink.
    times=np.linspace(0,30,1501); initial=np.array([0.,0.,p['Ta'],0.,0.]); rows=[]
    bounds=[0]+([ramp_s] if ramp_s>0 else [])+[30]
    for a,b in zip(bounds[:-1],bounds[1:]):
        sol=solve_ivp(rhs,(a,b),initial,method=method,dense_output=True,rtol=1e-9,atol=1e-11)
        if not sol.success: raise RuntimeError(sol.message)
        ix=(times>=a)&(times<=b) if a==0 else (times>a)&(times<=b)
        rows.append(sol.sol(times[ix])); initial=sol.y[:,-1]
    i,w,T,net,angle=np.concatenate(rows,axis=1)
    E=.5*p['L']*i*i+.5*p['J']*w*w+p['C']*(T-p['Ta'])
    R=p['R0']*(1+p['alpha']*(T-p['Ta'])) if feedback else np.full_like(T,p['R0'])
    return dict(time=times.tolist(),current_a=i.tolist(),rpm=(w*60/(2*np.pi)).tolist(),
                acceleration_rpm_s=((p['K']*i-p['b']*w)/p['J']*60/(2*np.pi)).tolist(),
                temperature_c=T.tolist(),voltage_v=[applied(t) for t in times],
                angle_rad=angle.tolist(),resistance_ohm=R.tolist(),
                energy_balance_error_j=float(np.max(np.abs(E-net))),
                parameters=p,settings=dict(voltage=voltage,ramp_s=ramp_s,inertia=inertia,load=load),
                source_kind='SYNTHETIC',solver=method)
