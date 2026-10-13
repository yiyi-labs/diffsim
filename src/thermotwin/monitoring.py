"""Partial-observation Kalman filter with explicit masks and Joseph covariance."""
import numpy as np
import torch

@torch.no_grad()
def observe(model,u,observations,mask,initial,dt=.5,q_density=.001,r_variance=1.):
    # Hyperparameters are predeclared demonstration assumptions, not measured sensor noise.
    x=np.array(initial,dtype=float); P=np.zeros((4,4))  # experiment supplies exact t0
    outputs=[x.copy()]; variances=[np.diag(P).copy()]; innovations=[np.full(4,np.nan)]
    inp=torch.tensor(u[:-1],dtype=next(model.parameters()).dtype)
    F,q=model.transitions(inp,dt); F=F.numpy(); q=q.numpy()
    A,_=model.matrices(inp)
    # Van Loan integrates continuous white-noise density over the SAME interval.
    N=len(A); block=torch.zeros(N,8,8,dtype=A.dtype); block[:,:4,:4]=A
    block[:,:4,4:]=torch.eye(4,dtype=A.dtype)*q_density; block[:,4:,4:]=-A.transpose(-1,-2)
    V=torch.matrix_exp(block*dt).numpy(); Q=V[:,:4,4:]@np.transpose(F,(0,2,1))
    for k in range(len(F)):
        x=F[k]@x+q[k]; P=F[k]@P@F[k].T+Q[k]; innovation=np.full(4,np.nan)
        visible=np.flatnonzero(mask[k+1])
        if len(visible):
            H=np.eye(4)[visible]; R=np.eye(len(visible))*r_variance
            err=observations[k+1,visible]-H@x; innovation[visible]=err
            gain=np.linalg.solve(H@P@H.T+R,H@P).T
            x=x+gain@err; J=np.eye(4)-gain@H; P=J@P@J.T+gain@R@gain.T
        P=(P+P.T)/2; outputs.append(x.copy()); variances.append(np.diag(P).copy()); innovations.append(innovation)
    return np.array(outputs),np.array(variances),np.array(innovations)
