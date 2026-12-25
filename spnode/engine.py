"""Calibration is separate from step(). No measured internal temperatures in step()."""
from .common import *
import ctypes as ct
from scipy.optimize import nnls
from .dynamics import flow,boundary_rates
from th.model import TH, blocks,zoh

lib=ct.CDLL(str(ROOT/'filter.dll'))
lib.filter.argtypes=[ct.c_int]+[ct.c_void_p]*8+[ct.c_double,ct.c_int,ct.c_void_p]
lib.products.argtypes=[ct.c_int]+[ct.c_void_p]*3
lib.filter.restype=lib.products.restype=None
eye=np.eye(4)

def fit_prior(ps):
    rows=[]
    for p in ps:
        for k in [0]+restarts(p):
            y=p['y'][k]
            rows.append([p['pid'],.2 if k else 1.,*(p['boundary'][k]-y[3]),*(y[:3]-y[3])])
    a=np.array(rows);pid,w,gap,target=a[:,0],a[:,1],a[:,2:4],a[:,4:]
    def fit(sel):
        scale=np.sqrt(np.average(gap[sel]**2,0,weights=w[sel]))
        z=gap/scale
        x=np.column_stack([np.ones(len(z)),z])
        sw=w[sel,None]**.5
        coef=np.linalg.lstsq(sw*x[sel],sw*target[sel],rcond=None)[0]
        return scale,coef,target-x@coef
    scale,coef,_=fit(w>0)
    residual=np.empty_like(target)
    for i in np.unique(pid):
        f=pid!=i
        residual[~f]=fit(f)[2][~f]
    gram=(residual.T*w)@residual/w.sum()
    return dict(scale=scale,coef=coef,gram=gram)

def moments(model,p):
    y=p['y'];u=p['u']
    phi,c,D=flow(model,u)
    a=np.column_stack((y[:-1],np.ones(len(u))))
    J=np.einsum('ngij,nj->ngi',D,a)
    ss=J[:,:,:,None]*J[:,:,None,:]
    err=y[1:]-np.einsum('nij,nj->ni',phi,y[:-1])-c
    X=np.concatenate([np.broadcast_to(eye,(len(u),1,4,4)),ss],1).transpose(0,2,3,1)
    # sufficient statistics for any diagonal V; two sums preserve equal record mass
    Z=np.concatenate([(err[:,:,None]*err[:,None,:])[...,None],
                      phi[:,:,None,:]*phi[:,None,:,:]+eye[:,:,None]*eye[:,None,:]],3)
    x=X.reshape(-1,4)
    v=np.diff(y,2,axis=0)**2/6
    small=(abs(np.diff(u[:,[2,3,1]],axis=0))<[.05,.05,.1]).all(1)
    stable=np.r_[False,small[:-1]&small[1:]]
    return dict(xx=x.T@x/len(u),xz=x.T@Z.reshape(-1,5)/len(u),z=Z.mean(0),
        var=v.mean(0),stable_n=int(stable.sum()),steady=v[stable].sum(0),total=v.sum(0),n=len(v),
        bias=err.mean(0),lag1=[np.corrcoef(e[:-1],e[1:])[0,1] for e in err.T])

def noise(mm,ratio=1.):
    mean=lambda name:np.mean([r[name] for r in mm],0)
    v=mean('var');v[3]*=ratio
    target=np.r_[1.,-v]
    raw=mean('z')@target
    eig,vec=np.linalg.eigh(raw)
    full=(vec*eig.clip(0))@vec.T
    gram=mean('xx')
    rhs=mean('xz')@target
    # QR-equivalent NNLS from the four normal equations.
    L=np.linalg.cholesky(gram)
    beta=nnls(L.T,np.linalg.solve(L,rhs))[0]
    return dict(R=v[3],V=v,scalar=eye*max(0,raw.trace()/4),full=full,beta=beta,eig=eig,
                condition=np.linalg.cond(gram))

def fit(ps,mm):
    return dict(priors=[fit_prior(ps)],noise=[noise(mm)])

def settings(cal,arm):
    if arm not in ('oracle','open_linear','D_linear','F_linear'):raise ValueError(arm)
    n=cal['noise'][0]
    physical=arm=='F_linear'
    mode=int(arm in ('D_linear','F_linear'))
    Q=n['full'] if arm=='D_linear' else np.zeros((4,4))
    return Q,n['beta'] if physical else -np.ones(4),n['R'],mode

def init(cal,d,tw,arm,truth=None):
    p=cal['priors'][0];param=settings(cal,arm)
    x=np.full(4,tw,dtype=float)
    if arm=='oracle':x[:]=truth
    else:x[:3]+=np.r_[1.,d/p['scale']]@p['coef']
    P=np.zeros((4,4))
    P[:3,:3]=p['gram'];P[3,3]=param[2]
    return (x,P),param

def contiguous(trans):
    return tuple(np.ascontiguousarray(a,dtype=float) for a in trans)
def run(trans,w,state,param):
    w=np.ascontiguousarray(w,dtype=float)
    q,beta,r,mode=param
    out=np.empty((len(w),14))
    lib.filter(len(w),*(a.ctypes.data for a in (*trans,w,*state,q,beta)),r,mode,out.ctypes.data)
    return out
def products(phi,tr=None):
    z=np.empty_like(phi,order='C')
    lib.products(len(z),phi.ctypes.data,None if tr is None else tr.ctypes.data,z.ctypes.data)
    return z

@torch.inference_mode()
def transfer(net,u,h=None,dyn=True):
    """Streaming exact ZOH. h carries only preceding completed TH blocks."""
    x=torch.as_tensor(u,dtype=torch.float64)[None]
    if isinstance(net,TH):x,h=net.prepare(x,h)
    else:x=x[...,:10]
    A,b,cap=net.system(x)
    f,c=zoh(A[0],b[0])
    if not dyn:return contiguous((f,c,np.zeros(1))),h
    g=boundary_rates(net,x,cap)[0]
    a=A[0]
    z=a.new_zeros(len(u),3,10,10)
    for j in (0,5):
        z[:,:,j:j+4,j:j+4]=a[:,None]
        z[:,:,j:j+4,j+4]=b[0,:,None]
    d=z[:,:,:5,5:]
    off=a-torch.diag_embed(a.diagonal(dim1=-1,dim2=-2))
    d[:,0,:4,:4]=off-torch.diag_embed(off.sum(-1))
    d[:,1,:4,:4]=-torch.diag_embed(g.sum(-1))
    d[:,1,:4,4]=(g*x[0,:,None,:2]).sum(-1)
    d[:,2]=z[:,0,:5,:5]-d[:,0]-d[:,1]
    D=torch.cat([torch.matrix_exp(5*v)[:,:,:4,5:] for v in z.split(1024)])
    return contiguous((f,c,D)),h
