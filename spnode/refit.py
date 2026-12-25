"""Rebuild paper comparators without using any outer labels or old supports."""
from .common import *
from th.solver import Step
from core.data import smooth, load_raw
from core.sindy import terms,theta,stlsq
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
import torch.nn as nn
import math, copy

class Batch:
    def __init__(self,ps):
        self.ps=ps
        self.u=torch.tensor(np.vstack([p["u"][:,:10] for p in ps]))
        self.y=torch.tensor(np.vstack([p["y"][1:] for p in ps]))
        self.x=torch.tensor(np.stack([p["y"][0] for p in ps]))
        lens=[len(p['u']) for p in ps]
        self.mask=torch.arange(max(lens))[None]<torch.tensor(lens)[:,None]
        self.index=torch.cumsum(self.mask.flatten().long(),0).reshape(self.mask.shape)-1
    def loss(self,net):
        a,b,_=net.system(self.u)
        out=Step.apply(a[self.index],b[self.index],self.x)
        return (out[self.mask]-self.y).square().mean()
    @torch.no_grad()
    def score(self,net):
        return self.loss(net).sqrt().item()

@torch.no_grad()
def cert(net,u):
    # A_S is affine in (I^2,w). Vertices suffice, check all rows afterwards.
    if isinstance(net,PhysicsLPTN):
        a,b,c=net.system(u)
        h=a*c.sqrt()[:,None]/c.sqrt()[None,:]
        return dict(maxrate=float(torch.linalg.eigvalsh(.5*(h+h.mT)).amax()))
    idx=ConvexHull(u[:,2:4].numpy()).vertices
    a=net.system(u[idx])[0].numpy().reshape(-1,4)
    lp=linprog([0]*4+[-1],A_ub=np.column_stack([a,np.ones(len(a))]),b_ub=np.zeros(len(a)),
           A_eq=[[1]*4+[0]],b_eq=[4],bounds=[(.05,None)]*4+[(None,None)],method="highs",options={"presolve":True})
    w=lp.x[:4]/lp.x[3]
    a=net.system(u)[0].numpy()
    return dict(maxrate=float(((a@w)/w).max()),weights=w.tolist())

def optimize(par,loss,n):
    """Eager L-BFGS, PyTorch strong Wolfe search, no compiler/toolchain discovery."""
    from torch.optim.lbfgs import _strong_wolfe
    history=[]; mem=[]
    prev=None; step=None
    def assign(x):
        with torch.no_grad():
            for p,t in zip(par,x.split([z.numel() for z in par])):
                p.copy_(t.view_as(p))
    def evaluate(x,a,d):
        assign(x+a*d)
        for p in par:p.grad=None
        val=loss()
        val.backward()
        history.append(float(val.detach())**.5)
        return float(val.detach()),torch.cat([(t.grad if t.grad is not None else torch.zeros_like(t)).flatten() for t in par])
    def take():
        nonlocal prev,step
        x=torch.cat([p.detach().flatten() for p in par])
        f,g=evaluate(x,0.,0.)
        ne=1
        for _ in range(n):
            if g.abs().max()<=1e-7:break
            if prev is not None:
                y=g-prev
                sy=y@step
                if sy>1e-10:
                    mem.append((step,y,1./sy))
                    if len(mem)>100:mem.pop(0)
            d=-g
            alpha=[]
            for a,b,c in reversed(mem):
                alpha.append((a@d)*c)
                d=d-alpha[-1]*b
            if mem:
                a,b,c=mem[-1]
                d=d*((a@b)/(b@b))
            for (a,b,c),t in zip(mem,reversed(alpha)):
                d=d+a*(t-c*(b@d))
            slope=g@d
            if slope>-1e-9:break
            t=min(1.,1./float(g.abs().sum())) if prev is None else 1.
            old=f;prev=g
            f,g,t,used=_strong_wolfe(evaluate,x,t,d,f,g,slope)
            step=t*d;x=x+step;ne+=used
            if ne>=n*5//4 or step.abs().max()<=1e-9 or abs(f-old)<1e-9:break
        assign(x)
    return None,take,history

def lptn(cfg,tr,va,choice=None):
    net=PhysicsLPTN(**cfg)
    from th.solver import Adam
    opt=Adam([dict(params=[net.raw] if net.fix_alpha else net.parameters(),lr=.05)])
    steps=200 if choice is None else choice['step']
    hist=[]; scores=[]; best=math.inf
    for k in range(1,steps+1):
        opt.zero_grad()
        loss=tr.loss(net)
        loss.backward()
        opt.step()
        opt.param_groups[0]["lr"]=.025*(1+math.cos(math.pi*k/200))
        hist.append(float(loss.detach())**.5)
        if choice is None and k%10==0:
            v=va.score(net)
            scores.append([k,v])
            if v<best:
                best,state,step=v,copy.deepcopy(net.state_dict()),k
    if choice is None: net.load_state_dict(state)
    use=choice is None or choice['lb']
    lb_hist=[]
    if use:
        _,take,lb_hist=optimize(list(net.parameters()),lambda:tr.loss(net),60)
        take()
        if choice is None:
            v=va.score(net)
            scores.append(["lb",v])
            if v>best:net.load_state_dict(state);use=False
            else:best=v
    return net,dict(cfg=cfg,step=step if choice is None else steps,lb=use,training=hist,
                    lb_history=lb_hist,validation=scores,val=best if choice is None else None)

def identify(tr,va,lam=None):
    u=tr.u.numpy()
    pairs=[]
    for p in tr.ps:
        mid=np.arange(len(p['u']))*10+5
        pairs.append([z[mid] for z in smooth(load_raw(p['pid'])[1])])
    t,d=[np.vstack(v) for v in zip(*pairs)]
    X=[theta(u,t,i) for i in range(4)]
    lower=[np.array([r[4] for r in terms(i)]) for i in range(4)]
    sweep=[]
    for l in ([lam] if lam is not None else [0.,.005,.01,.02,.04,.07,.1,.15,.2,.3]):
        c=np.stack([stlsq(X[i],d[:,i],l,lower[i]) for i in range(4)])
        if lam is not None:return c
        net=SINDy(c)
        sweep.append(dict(lam=l,terms=net.n_terms(),val=va.score(net),coef=c))
    v=min(x['val'] for x in sweep)
    choice=min((x for x in sweep if x['val']<=v*1.05),key=lambda x:(x['terms'],x['val']))
    return choice,sweep

def refine(c,tr,va,u,rounds=None):
    net=SINDy(c)
    mask=net.coef!=0
    sign=net.coef[mask].sign()
    x=nn.Parameter(net.coef[mask].abs().log())
    def build():
        net.coef=torch.zeros_like(net.coef).masked_scatter(mask,sign*x.exp())
        return net
    _,take,hist=optimize([x],lambda:tr.loss(build()),20)
    best,wait,state,idx=math.inf,0,None,-1
    scores=[]
    for k in range(1+(10 if rounds is None else rounds)):
        if k:take()
        with torch.no_grad(): build()
        if rounds is not None: continue
        v=va.score(net)
        proof=cert(net,u)
        print(tr.ps[0]['pid'],'round',k,v,proof['maxrate'],flush=True)
        scores.append([k,v,proof])
        if proof['maxrate']<0 and v<best:
            state,best,idx,wait=net.coef.clone(),v,k,0
        else:
            wait+=1
            if state is not None and wait>=2:break
    if rounds is not None:return net,dict(training=hist,rounds=rounds)
    if state is None: raise ValueError('no stable sparse model')
    net.coef=state
    return net,dict(val=best,rounds=idx,training=hist,validation=scores)

def train(f,m):
    out=OUT/f;out.mkdir(parents=True,exist_ok=True)
    final=path(f,m,0)
    if final.exists():return f,m,"saved"
    print('training',f,m,flush=True)
    ids=inner(f); cut=math.ceil(len(ids)/5)
    ps=[profile(i) for i in ids]
    va,tr,allp=Batch(ps[:cut]),Batch(ps[cut:]),Batch(ps)
    if m=='LPTN':
        options=[]
        for g in (.7,1.):
            for fixed in (True,False):
                net,info=lptn(dict(gamma=g,fix_alpha=fixed),tr,va)
                info['proof']=cert(net,allp.u)
                print(f,m,g,fixed,info['val'],info['proof'],flush=True)
                options.append((net,info))
        prev,win=min((x for x in options if x[1]['proof']['maxrate']<0),key=lambda x:x[1]['val'])
        cfg=win['cfg']
        net,refit=lptn(cfg,allp,None,win)
        sweep=[x[1] for x in options]
    else:
        cfg={}
        pick,sweep=identify(tr,va)
        print(f,'selected',pick['lam'],pick['terms'],flush=True)
        prev,win=refine(pick['coef'],tr,va,allp.u)
        win['lam']=pick['lam']
        support=identify(allp,None,win['lam'])
        net,refit=refine(support,allp,None,allp.u,win['rounds'])
        refit['pre_support']=np.flatnonzero(support)
    proof=cert(net,allp.u)
    fallback=proof['maxrate']>=0
    if fallback:net=prev
    trained=ids[cut:] if fallback else ids
    info=dict(train=trained,selection=ids[:cut],inner_fit=ids[cut:],sweep=sweep,winner=win,
              refit=refit,refit_proof=proof,fallback=fallback,proof=cert(net,allp.u),
              dynamics_params=len(net.names)+int(not net.fix_alpha) if m=='LPTN' else net.n_terms())
    save(final.with_suffix('.json'),info)
    torch.save(dict(cfg=cfg,state=net.state_dict(),train=trained),final)
    return f,m,info['dynamics_params'],win['val'],info['proof'],fallback

if __name__=='__main__':
    if len(sys.argv)==3:print(train(sys.argv[1],sys.argv[2]))
    else:parallel(train,[(f,m) for m in ('SINDy','LPTN') for f in SPLITS if not sys.argv[1:] or m==sys.argv[1]])