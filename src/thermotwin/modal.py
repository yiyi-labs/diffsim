"""Frozen thermal eigenmodes and the PDE-to-ODE teaching bridge (FP64)."""
import numpy as np
from scipy.linalg import expm, eigh


def thermal_modes(A, capacity, horizon_s=600., sensors=(1,2,3)):
    A=np.asarray(A,dtype=float); C=np.asarray(capacity,dtype=float)
    if A.shape!=(4,4) or C.shape!=(4,) or np.any(C<=0): raise ValueError('Invalid thermal operator')
    root=np.sqrt(C); S=-root[:,None]*A/root[None,:]
    if not np.allclose(S,S.T,atol=1e-8): raise ValueError('Thermal operator must be C-symmetric')
    values,Q=eigh((S+S.T)/2)
    if values[0]<-1e-8: raise ValueError('Unstable thermal operator')
    values=np.maximum(values,0.)
    modes=Q/root[:,None]
    # Deterministic sign for display; repeated eigenvalues define a subspace, not unique vectors.
    for j in range(4):
        if modes[np.argmax(np.abs(modes[:,j])),j]<0: modes[:,j]*=-1
    perturb=modes/np.max(np.abs(modes),axis=0)*5.
    time=np.linspace(0,horizon_s,121)
    responses=np.exp(-time[:,None,None]*values[None,:,None])*perturb.T[None,:,:]
    reference=np.stack([expm(A*t)@perturb for t in time]).transpose(0,2,1)
    reconstructed=-(modes*values)@modes.T@np.diag(C)
    return {'time_s':time.tolist(),'decay_rates_per_s':values.tolist(),
            'time_constants_s':[float(1/v) if v>1e-12 else None for v in values],
            'weighted_modes':modes.tolist(),'perturbations_c':perturb.T.tolist(),
            'responses_c':responses.tolist(),'sensors':list(sensors),
            'sensor_responses_c':responses[:,:,list(sensors)].tolist(),
            'reconstruction_error':float(np.max(np.abs(reconstructed-A))),
            'orthogonality_error':float(np.max(np.abs(modes.T@np.diag(C)@modes-np.eye(4)))),
            'exponential_error_c':float(np.max(np.abs(reference-responses))),
            'assumption':'Frozen input; relative capacities; each mode scaled to max |delta T(0)|=5 C',
            'horizon_s':horizon_s,'repeated_eigenvalue_note':'Individual vectors in a repeated eigenspace are not unique.'}


def pde_bridge(alpha=.05):
    time=np.linspace(0,2,41); dense=np.linspace(0,1,257)
    analytic=lambda x:30*np.exp(-alpha*np.pi**2*time[:,None])*np.sin(np.pi*x)+10*np.exp(-4*alpha*np.pi**2*time[:,None])*np.sin(2*np.pi*x)
    grids=[]
    for n in [4,8,16]:
        dx=1/(n+1); x=np.linspace(0,1,n+2); L=alpha/dx**2*(np.diag(np.full(n,-2.))+np.diag(np.ones(n-1),1)+np.diag(np.ones(n-1),-1))
        initial=30*np.sin(np.pi*x[1:-1])+10*np.sin(2*np.pi*x[1:-1])
        v=np.array([expm(L*t)@initial for t in time]); v=np.pad(v,((0,0),(1,1)))
        exact=analytic(x)
        grids.append({'nodes':n,'dx':dx,'x':x.tolist(),'temperature_c':(20+v).tolist(),
                      'matrix':L.tolist(),'max_error_c':float(np.max(np.abs(v-exact))),
                      'energy':(dx*np.sum(v*v,axis=1)).tolist(),
                      'numerical_modes':[(2*dx*(v*np.sin(k*np.pi*x))).sum(1).tolist() for k in [1,2]]})
    return {'time_s':time.tolist(),'x':dense.tolist(),'analytic_temperature_c':(20+analytic(dense)).tolist(),
            'grids':grids,'alpha':alpha,'boundary_c':20.,'source_kind':'SYNTHETIC',
            'assumption':'Uniform centered differences, Dirichlet boundary; matrix exponential isolates spatial error.'}
