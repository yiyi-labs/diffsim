"""Physical stator anchors and a shared correction projected to PM only."""
from .dataset import *
from th.model import TH
def features0(raw,tw):
    ta,tc,d,q,n,x,y=np.asarray(raw,dtype=float).T
    return np.column_stack([ta-tw,tc-tw,abs(n)/1e3,(x*x+y*y)/1e4,
                           (d*d+q*q)/1e4,x/100,(d*x+q*y)/1e4])
def features(a,st):
    return np.column_stack([np.ones(len(a)),a[:,:2]/st['scale'],(a[:,2:]-st['mean'])/st['std']])
def learn_scale(a,w):
    mean=w@a[:,2:]
    return dict(scale=np.sqrt(w@(a[:,:2]**2)),mean=mean,std=np.sqrt(w@((a[:,2:]-mean)**2)))
def design0(model,raw,tw):
    x=features(features0(raw,tw),model['stats'])
    return x@model['S']['coef'],x@model['S']['offset']
def stats_for(tr,y,cal):
    # x0 = [Tw,Tw,Tw,Tw]. Right-end winding enters only after each full interval.
    state,par=en.init(cal,np.zeros(2),y[0,3],D)
    state[0][:]=y[0,3]
    out=en.run(tr,y[1:,3],state,par)
    v=en.products(tr[0],out)[:,0,:3]
    return out[:,4],v
@torch.inference_mode()
def make(net,i):
    p=enrich(i)
    k=np.array([0]+restarts(p))
    y=np.stack([p['y'][j:j+361] for j in k])
    u=np.stack([p['u'][j:j+360] for j in k])
    z=torch.as_tensor(u,dtype=torch.float64)
    if isinstance(net,TH):z,_=net.prepare(z)
    else:z=z[...,:10]
    A,b,_=net.system(z)
    phi,c=en.zoh(A,b)
    phi,c=map(np.ascontiguousarray,(phi,c))
    return features0(p['raw'][10*k],y[:,0,3]),y,[(phi[j],c[j],np.zeros(1)) for j in range(6)]
def tape(records,ids,cal):
    a,y,trs=zip(*(records[i] for i in ids))
    y=np.concatenate(y)
    vals=[stats_for(tr,q,cal) for tr,q in zip([v for tt in trs for v in tt],y,strict=True)]
    base,M=map(np.stack,zip(*vals))
    w=np.tile([.5,.1,.1,.1,.1,.1],len(ids))/len(ids)
    return np.concatenate(a),y,base,M,w
def solve(t):
    a,y,base,M,w=t
    stats=learn_scale(a,w)
    X=features(a,stats);tar=y[:,0,:3]-y[:,0,3,None]
    gram=X.T@(w[:,None]*X);reg=np.diag([0.]*3+[.02]*5)
    rhs=X.T@(w[:,None]*tar)
    anchor=np.linalg.solve(gram+reg,rhs)
    init=X@anchor
    W=np.full(360,1/360);W[:60]+=1/60
    model=dict(stats=stats,anchor=anchor)
    # Only the PM and one common readout coefficient are free. Yoke and tooth stay anchored.
    target=y[:,1:,0]-base-np.sum(M[:,:,1:]*init[:,None,1:],axis=2)
    mat=np.stack([M[:,:,0],M[:,:,1]+M[:,:,2]],axis=2)
    dims=2
    g=(mat.transpose(0,2,1)*W)@mat
    h=np.einsum('nkd,nk,k->nd',mat,target,W)
    lhs=np.einsum('ni,nj,nab->iajb',X*w[:,None],X,g,optimize=True).reshape(8*dims,-1)/3
    rhs0=(X.T@(w[:,None]*h))/3
    scale=np.diag([1.,2.])
    lhs+=np.kron(gram/9+reg/3,scale)
    rhs0[:,0]+=rhs[:,0]/9
    vec=np.linalg.solve(lhs,rhs0.ravel())
    delta=abs(lhs@vec-rhs0.ravel()).max()
    eig=np.linalg.eigvalsh(lhs)
    assert eig.min()>0 and delta<1e-8
    sol=vec.reshape(8,dims)
    coef=np.column_stack([sol[:,0],anchor[:,1:]])
    offset=sol[:,1]
    state=X@coef;change=X@offset
    pred=base+np.sum(state[:,None,:]*M,axis=2)+(M[:,:,1]+M[:,:,2])*change[:,None]
    total=w@((np.sum((state-tar)**2,axis=1)+2*change**2)/9+((pred-y[:,1:,0])**2@W)/3)
    total+=.02/3*(np.sum(coef[3:]**2)+2*np.sum(offset[3:]**2))
    model['S']=dict(coef=coef,offset=offset,lhs=lhs,rhs=rhs0.ravel(),min_eig=eig[0],
             condition=eig[-1]/eig[0],residual=delta,objective=total)
    return model
