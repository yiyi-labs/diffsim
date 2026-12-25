"""Causal TES electrical readout and triangular convex blending."""
from .dataset import *
from scipy.signal import lfilter
from itertools import product
RHO=math.exp(-5/60)
def signals(raw,winding):
    """A row describes one completed 5-second interval. No future differences."""
    r=raw.reshape(-1,10,7)
    w,d,q=r[:,:,4]/1000,r[:,:,5]/100,r[:,:,6]/100
    mean=lambda v:v.mean(1)
    tw=np.where(np.isfinite(winding),winding,20.)
    speed=mean(w)
    X=np.column_stack([np.ones(len(w)),mean(q),mean(np.sign(q)),(q[:,-1]-q[:,0])/4.5,
        speed,mean(w*d),mean(w*d*d),mean(w*q*q),mean(w*d**3),mean(w*d*q*q),
        mean(q)*(tw-20),speed*(tw-20)])
    return X,mean(r[:,:,3]),speed
@lru_cache(49)
def train_signals(i):
    p=enrich(i)
    tw=p['y'][1:,3]
    X,U,w=signals(p['raw'][:10*len(tw)],tw)
    return X,U,w*(p['y'][1:,0]-tw),np.full(len(w),1/len(w))
def scale(e):
    return float(1.4826*np.median(abs(e-np.median(e))))
def ols(X,y,weight):
    b=np.sqrt(weight)
    coef,_,rank,_=np.linalg.lstsq(X*b[:,None],y*b,rcond=None)
    assert rank==X.shape[1]
    return coef
def electrical_fit(ids):
    X,U,M,weight=[np.concatenate(z) for z in zip(*(train_signals(i) for i in ids))]
    A=np.column_stack([X,M])
    hist=[];wt=weight
    for n in range(9):
        coef=ols(A,U,wt)
        residual=U-A@coef
        sigma=scale(residual)
        hist.append(dict(step=n,t=coef[-1],sigma=sigma,rmse=rms(residual)))
        if n<8:
            wt=weight*(1.345*sigma/np.maximum(abs(residual),1.345*sigma))
    gamma=ols(X,M,wt)
    orth=M-X@gamma
    return dict(b=coef[:-1],t=coef[-1],gamma=gamma,sigma=sigma,
         partial_energy=(wt@orth**2)/(wt@M**2),train=ids,history=hist)
def toarrays(ec):
    return {**ec,'b':np.array(ec['b']),'gamma':np.array(ec['gamma'])}
def design(ec,cal,raw,w,trans,o,d):
    """Signed robust voltage score. No high-temperature gate or feedback to the thermal state."""
    m=en.products(trans[0])[:,0,0]
    assert m.min()>=-1e-12 and m.max()<=1+1e-12
    X,U,speed=signals(raw,w)
    valid=np.isfinite(w)
    g=np.where(valid,speed*ec['t'],0.)
    pred=X@ec['b']+g*(d-np.where(valid,w,0.))
    residual=np.clip(U-pred,-3*ec['sigma'],3*ec['sigma'])
    inputs=np.column_stack([g*residual,g*g])
    moments=lfilter([1.],[1.,-RHO],inputs,axis=0)
    e=moments[:,0]/(moments[:,1]+ec['sigma']**2/cal['priors'][0]['gram'][0,0])
    return np.column_stack([m*(o-d),(1-m)*(o-d),m*e,(1-m)*e])
def flow(net,u,h=None):
    return en.transfer(net,u,h,False)[0]
def observed(cal,tr,boundary,w,arm):
    st,param=en.init(cal,boundary-w[0],w[0],arm)
    return en.run(tr,w[1:],st,param)
def solve(G,h):
    # Exact minimization over both triangles by checking all affine faces.
    # Coordinates are (a0,a1,b0,b1), so each node uses (i,i+2).
    points=np.array([[0.,0.],[1.,0.],[0.,1.]])
    faces=[(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]
    opts=[]
    for pair in product(faces,repeat=2):
        start=np.zeros(4);B=[]
        for j,face in enumerate(pair):
            start[j::2]=points[face[0]]
            for k in face[1:]:
                col=np.zeros(4)
                col[j::2]=points[k]-points[face[0]]
                B.append(col)
        x=start.copy()
        if B:
            A=np.array(B).T
            x+=A@np.linalg.lstsq(A.T@G@A,A.T@(h-G@x),rcond=None)[0]
        if x.min()>=-1.e-10 and (x[:2]+x[2:]).max()<=1+1.e-10:
            opts.append((x@G@x-2*h@x,x))
    val,x=min(opts,key=lambda a:a[0])
    grad=G@x-h
    gap=max(grad@(x-v) for _,v in opts)
    assert gap<1e-7
    return x,float(gap)
