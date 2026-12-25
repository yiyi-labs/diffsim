"""Six development folds. One calibration and five matched observation settings per model."""
from .calibrate import fit,pack,batch,SPNode
from .metrics import *
from .electric import observed
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse

ARMS=('oracle','open_linear','D_linear','F_linear','TES')
NAMES={'TH':'SP-NODE','LPTN':'LPTN','SINDy':'SINDy'}
CONTEXT=('start','matched','reset')

def calibrate(f,m,s):
    net=load(f,m,s)
    train=SPLITS[f]['train'];held=SPLITS[f]['validation']
    if s:
        ref=SPNode(ARCHIVE/f/str(s))
        assert sha(path(f,m,s))==ref.dynamics_sha and sorted(ref.training_profiles)==sorted(train)
    else:
        info=read(ARCHIVE/f/(m+'.json'))
        ck=torch.load(ARCHIVE/f/(m+'.pt'),weights_only=True,map_location='cpu')
        assert info['train']==ck['train'] and sorted(info['train'])==sorted(train)
        assert not set(held)&set(info['selection']+info['inner_fit'])
    cal,sm,te,rows=fit(net,train,inner(f))
    assert sorted(te['train'])==sorted(train) and not set(te['train'])&set(held)
    if s:
        # Exact archive correspondence up to numerical representation of sub-ulp coefficients.
        v=np.frombuffer(pack(net,cal,sm,te),'<f8')
        delta=float(np.max(abs(v-ref.params)))
        assert delta<1e-7,(f,m,s,delta)
    else:delta=None
    return net,cal,sm,te,delta

def job(args):
    f,m,s=args
    net,cal,sm,te,delta=calibrate(f,m,s)
    key=dict(group=f[0],fold=f,model=NAMES[m],seed=s)
    stats=[];errors={};hot={}
    model=SPNode(ARCHIVE/f/str(s)) if s else None
    def score(i,sc,j,y,seq):
        a=np.stack(seq)-y[None,1:]
        h=y[1:,0]>=90
        errors[i,sc,j]=a[:,:,0].copy()
        hot[i,sc,j]=h
        for arm,r in zip(ARMS,windows(a,h),strict=True):
            stats.append(dict(**key,pid=i,scene=sc,j=j,arm=arm,**r))
    maxgap=0.
    for i in SPLITS[f]['validation']:
        p=enrich(i)
        for j,k,u,y in streams(p):
            raw=p['raw'][10*k:10*(k+len(u))]
            tr=en.transfer(net,u)[0]
            pred=[]
            for arm in ARMS[:-1]:
                state,params=en.init(cal,p['boundary'][k]-y[0,3],y[0,3],arm,y[0])
                pred.append(en.run(tr,y[1:,3],state,params)[:,4:8])
            tes=batch(net,cal,sm,te,raw,y[:,3])[1][:,4:8]
            if model:
                live=model.predict(raw,y[:,3])
                gap=float(np.max(abs(live-tes)))
                assert gap<1e-7,(f,s,i,j,gap)
                maxgap=max(maxgap,gap)
                tes=live
            pred.append(tes)
            if not j:full=pred
            else:score(i,'matched',j,y,[v[k:k+360] for v in full])
            score(i,'reset' if j else 'start',j,y,pred)
    print('calibrated',f,m,s,'pack gap',delta,'online gap',maxgap,flush=True)
    audit=dict(**key,training=len(te['train']),held=len(SPLITS[f]['validation']),S_loss=sm['S']['objective'],
               TE_loss=te['objective'],KKT=te['optimality_gap'],pack_gap=delta,online_gap=maxgap if s else None)
    # Calibrated values for evaluating new records, excluding any intermediate moment arrays.
    pars=dict(train=te['train'],D=cal,stats=sm['stats'],S={k:sm['S'][k] for k in ('coef','offset')},
              electric={k:te['electric'][k] for k in ('b','t','sigma','gamma')},TE=te['weights']['TE'])
    return stats,errors,hot,audit,pars

def paired(profiles):
    mult=np.random.default_rng(48013).integers(49,size=(5000,49))
    wt=np.vstack([np.ones(49),np.stack([np.bincount(r,minlength=49) for r in mult])])
    rows=[]
    for (g,sc,arm),z in profiles.groupby(['group','scene','arm']):
        est={}
        for name,part in z.groupby('model'):
            trials=[]
            for seed,q in part.groupby('seed'):
                q=q.sort_values('pid')
                assert q.pid.tolist()==IDS
                est0={}
                for v in ('pm','pm5','pm30','four'):
                    n=q[{'pm5':'n5','pm30':'n30'}.get(v,'n')].to_numpy()
                    est0[v]=np.sqrt((wt@(n*q[v].to_numpy()**2))/(wt@n))
                h=wt@q.hot.to_numpy()
                est0['rate']=np.divide(wt@q.severe.to_numpy(),h,out=np.full(len(wt),np.nan),where=h>0)
                est0['fail']=wt@q.fail.to_numpy()/49
                trials.append(est0)
            est[name]={k:np.mean([v[k] for v in trials],0) for k in trials[0]}
        for other in ('LPTN','SINDy'):
            for v,x in est['SP-NODE'].items():
                y=est[other][v]
                diff=x-y
                lo,hi=np.nanquantile(diff[1:],[.025,.975])
                rows.append(dict(group=g,scene=sc,arm=arm,metric=v,reference=other,SP_NODE=x[0],other=y[0],
                    delta=diff[0],low=lo,high=hi,valid=int(np.isfinite(diff[1:]).sum())))
    return rows

def run(destination,workers):
    verify_source()
    destination.mkdir(exist_ok=False,parents=True)
    profile_rows=[];seed_rows=[];audits=[]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for m in NAMES:
            for s in (SEEDS if m=='TH' else (0,)):
                for g in 'fr':
                    allrows=[];errors={};hot={}
                    for records,e,h,a,pars in ex.map(job,[(f,m,s) for f in SPLITS if f[0]==g]):
                        allrows.extend(records);errors.update(e);hot.update(h);audits.append(a)
                        if not s:save(destination/'calibration'/a['fold']/(m+'.json'),pars)
                    data0=pd.DataFrame(allrows).sort_values(['pid','j'])
                    def aggregate(q,profiles=False):
                        keys=[(i,sc,j) for i,j in zip(q.pid,q.j)]
                        x=np.concatenate([errors[k][ix] for k in keys])
                        h=np.concatenate([hot[k] for k in keys])
                        return pool(q,x,x[h],profiles)
                    for (sc,arm),part in data0.groupby(['scene','arm']):
                        ix=ARMS.index(arm)
                        ctx=dict(group=g,model=NAMES[m],seed=s,scene=sc,arm=arm)
                        values=[]
                        for i,q in part.groupby('pid'):
                            r=aggregate(q);values.append(r)
                            profile_rows.append(dict(**ctx,pid=i,fold=q.fold.iloc[0],**r))
                        assert len(values)==49
                        seed_rows.append(dict(**ctx,**aggregate(part,pd.DataFrame(values))))
    ps=pd.DataFrame(profile_rows);ss=pd.DataFrame(seed_rows)
    summary=ss.drop(columns='seed').groupby(['group','model','scene','arm'],as_index=False).mean(numeric_only=True)
    for name,rows in [('profiles',ps),('seeds',ss),('summary',summary),('audit',audits),('paired',paired(ps))]:
        outcsv(destination/(name+'.csv'),rows)
    print(summary[summary.arm=='TES'][['group','model','scene','pm','four','rate']].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args.destination,args.workers)
