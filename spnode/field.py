"""Reproduce the SP-NODE diagnostic stress/replay tables from the final 18 fold packs."""
from .dataset import *
from .runtime import SPNode
from .metrics import windows
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
def confirm(e,tol=2.):
    good=np.abs(e)<=tol
    t=np.flatnonzero(good)
    c=np.flatnonzero(np.convolve(good,np.ones(12,dtype=int),'valid')==12) if len(e)>=12 else []
    return (5*(t[0]+1) if t.size else np.inf, 5*(c[0]+12) if len(c) else np.inf)
def distort(i,raw,w):
    rng=np.random.default_rng([48013,i])
    noisy=raw+rng.normal(size=raw.shape)*[.25,.25,.5,.5,10,.5,.5]
    yield 'noise',noisy,w+rng.normal(0,.5,len(w)),None
    x=raw.copy();x[:,1]+=2
    yield 'coolant+2',x,w,None
    yield 'delay10',raw[np.maximum(np.arange(len(raw))-20,0)],w[np.maximum(np.arange(len(w))-2,0)],None
    rng=np.random.default_rng([48013,i,1])
    idx=np.arange(len(raw))
    idx[rng.random(len(idx))<.05]=0
    y=w.copy()
    y[1:][rng.random(len(w)-1)<.05]=np.nan
    yield 'drop5pct',raw[np.maximum.accumulate(idx)],y,None
    yield 'winding+2',raw,w+2,None
    for length in [12,60]:
        y=w.copy();y[61:61+length]=np.nan
        yield 'miss'+str(length*5),raw,y,60+length

def tapes(i,j,raw,w):
    if j:
        # Same perturbation laws, independently started windows.
        rng=np.random.default_rng([48013,i,3,j])
        u=raw+rng.normal(size=raw.shape)*[.25,.25,.5,.5,10,.5,.5]
        yield 'noise',u,w+rng.normal(0,.5,len(w)),None
        rng=np.random.default_rng([48013,i,4,j])
        ids=np.arange(len(raw));ids[rng.random(len(ids))<.05]=0
        z=w.copy();z[1:][rng.random(len(w)-1)<.05]=np.nan
        yield 'drop5pct',raw[np.maximum.accumulate(ids)],z,None
    for name,x,t,end in distort(i,raw,w):
        if not j or name not in ('noise','drop5pct'):yield name,x,t,end
    for name,index,offset in [('uq+0.5',3,.5),('uq-0.5',3,-.5),('coolant-2',1,-2)]:
        u=raw.copy();u[:,index]+=offset
        yield name,u,w,None
    yield 'winding-2',raw,w-2,None

def score(v,y,base):
    e=v[:,4:8]-y[1:]
    z=windows(e[None],y[1:,0]>=90)[0]
    z.update(pm1=rms(e[:12,0]),prior=rms(v[:,0]-y[1:,0]),delta_max=np.max(abs(v[:,4]-base[:,4])),
             delta_rms=rms(v[:,4]-base[:,4]))
    return z

def stress(i,j,k,model,raw,y,v):
    for name,u,t,end in tapes(i,j,raw,y[:,3]):
        stream=model.start(u[0],t[0],k)
        pred=stream.advance(u[:10*len(v)],t[1:])
        miss=~np.isfinite(t[1:])
        assert np.isfinite(pred).all() and np.array_equal(pred[miss,:4],pred[miss,8:12])
        z=score(pred,y,v)
        if end:
            delta=pred[:,4]-v[:,4]
            z.update(recover=confirm(pred[end:,4]-y[end+1:,0])[1],rejoin=confirm(delta[end:],.1)[1],
               gap_pm=rms(pred[60:end,4]-y[61:end+1,0]),gap_ref=rms(v[60:end,4]-y[61:end+1,0]),
               next5=rms(pred[end:end+60,4]-y[end+1:end+61,0]),next5_ref=rms(v[end:end+60,4]-y[end+1:end+61,0]))
        yield dict(test=name,missing=miss.sum(),**z)

def replay(model,p,k,y,cont,snap):
    for minutes in (5,15,30,None):
        start=max(0,k-12*minutes) if minutes else 0
        stream=model.start(p['raw'][10*start],p['y'][start,3],start)
        hist=stream.advance(p['raw'][10*start:10*k],p['y'][start+1:k+1,3])
        assert stream.block==k
        if not minutes:
            assert np.array_equal(hist,cont[:k]) and np.array_equal(stream._state,snap._state)
        x=stream.advance(p['raw'][10*k:10*(k+360)],y[1:,3])
        if not minutes:assert np.array_equal(x,cont[k:k+360])
        yield str(minutes or 'all'),k-start,x

def stats(d):
    w=d.n.to_numpy()
    ans=dict(records=d.pid.nunique(),episodes=len(d),n=w.sum(),hot=d.hot.sum(),severe=d.severe.sum(),
             rate=ratio(d.severe.sum(),d.hot.sum()),over_rate=ratio(d.over5.sum(),d.hot.sum()),
             confirm=med(d.confirm),entry=med(d.entry),fail=d.fail.mean(),bias=np.average(d.bias,weights=w),
             longest=d.longest.max(),worst_under=d.under.max(),hot_under=d.hot_under.max(),
             hot_over=d.hot_over.max(),max_change=d.delta_max.max())
    for k in ('pm','pm1','pm5','pm30','four','tooth','yoke','winding','prior','delta_rms','late'):
        weight=d.late_n if k=='late' else (np.ones(len(d)) if k in ('pm1','pm5','pm30') else w)
        ans[k]=np.sqrt(ratio(np.nansum(d[k]**2*weight),weight.sum()))
    if 'available' in d:
        ans.update(blocks=d.available.mean(),whole=(d.available==d.block).mean())
    if 'missing' in d:
        ans['missing']=d.missing.sum()
        if d.rejoin.notna().any():
            for k in ('gap_pm','gap_ref','next5','next5_ref'):ans[k]=rms(d[k])
            for k in ('recover','rejoin'):
                ans[k]=med(d[k]);ans[k+'_fail']=np.isinf(d[k]).mean()
    return ans


def job(pair):
    f,s=pair;net=SPNode(ARCHIVE/f/str(s))
    field=[];hist=[]
    for i in SPLITS[f]['validation']:
        p=enrich(i)
        for j,k,u,y in streams(p):
            ctx=dict(group=f[0],seed=s,pid=i,j=j,block=k)
            raw=p['raw'][10*k:10*(k+len(u))] if j else p['raw']
            v=net.start(raw[0],y[0,3],k).advance(raw[:10*len(u)],y[1:,3])
            sc='reset' if j else 'start'
            field.append(dict(**ctx,scene=sc,test='clean',missing=0,**score(v,y,v)))
            for a in stress(i,j,k,net,raw,y,v):field.append(dict(**ctx,scene=sc,**a))
            if not j:
                cont=v
                snap=net.start(raw[0],y[0,3])
                continue
            low=snap.block
            snap.advance(p['raw'][10*low:10*k],p['y'][low+1:k+1,3])
            base=cont[k:k+360]
            with TemporaryDirectory(dir=PROJECT) as tmp:
                path=Path(tmp)/'state.bin';snap.save(path)
                recovered=net.resume(path,k).advance(raw,y[1:,3])
            assert np.array_equal(recovered,base)
            for name,length,x in [('0',0,v),('matched',k,base),('snapshot',k,recovered),*replay(net,p,k,y,cont,snap)]:
                hist.append(dict(**ctx,history=name,available=length,**score(x,y,base)))
    return field,hist
def main(dest):
    verify_source()
    dest.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts=list(pool.map(job,[(f,s) for f in SPLITS for s in SEEDS]))
    for i,name,col in [(0,'field','test'),(1,'history','history')]:
        frame=pd.DataFrame([row for part in parts for row in part[i]])
        if name=='history':frame['scene']='reset'
        rows=[dict(group=g,scene=sc,case=c,seed=s,**stats(v))
              for (g,sc,c,s),v in frame.groupby(['group','scene',col,'seed'])]
        keys=['group','scene','case']
        avg=pd.DataFrame(rows).drop(columns='seed').groupby(keys,as_index=False).mean(numeric_only=True)
        label=name+'_summary.csv'
        ref=pd.read_csv(PROD/'evidence'/label).set_index(keys).sort_index()
        calc=avg.set_index(keys).sort_index()
        assert ref.index.equals(calc.index)
        np.testing.assert_allclose(calc[ref.columns],ref,atol=1e-8,rtol=0,equal_nan=True)
        outcsv(dest/label,avg)
        print(label,len(frame),'windows verified')
if __name__=='__main__':main(Path(sys.argv[1]))
