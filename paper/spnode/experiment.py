"""Supplementary O/W/T experiments. Run from sim with Python -B; no fit, no external evaluation."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import ctypes as ct, sys, pathlib, argparse, subprocess, tempfile, hashlib, json, platform
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch, psutil
from spnode.controls import load_fold
from spnode.dataset import IDS, SPLITS, SEEDS, verify_source, enrich, streams, read, sha, PROD
from spnode.dynamics import frozen_th
from th.model import zoh,TH
from core.lptn import SPEC
MODELS=['SP-NODE','LPTN','SINDy']
C=('group','model','seed','arm')
FLAGS=['-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-static','-shared','-Wl,--no-insert-timestamp']
def compile_kernel(tmp):
    orig=(ROOT/'spnode/tes.cpp').read_text('utf8')
    body=orig[orig.index('static void step('):orig.index('API void tes_run')]
    body=body.replace('void step(','void common_step(').replace('double *y){','double *y,int body,const double* par){')
    body=body.replace('transfer(p,s,r,A);','common_flow(p,s,r,A,body,par);')
    kernel=(HERE/'bench.cpp').read_text('utf8').replace('// INSERT_STEP',body)
    src=tmp/'kernels.cpp'
    src.write_text(orig+'\n'+kernel,encoding='utf8')
    out=tmp/'compare.dll'
    subprocess.run(['g++',*FLAGS,str(src),'-o',str(out)],check=True)
    dll=ct.CDLL(str(out))
    I,V=ct.c_int,ct.c_void_p
    dll.evaluate.argtypes=[I,I,V,V,I,V,V,V,V,V]
    dll.evaluate.restype=None
    return dll
def pack(name,fold,seed):
    model=load_fold(name,fold,seed or None)
    if seed:
        return model.params,np.zeros(1),frozen_th(fold,seed)[0],model
    net=model.net
    if name=='LPTN':
        params=net.params()
        par=np.array([float(params[k]) for k in SPEC]+[net.gamma,float(net.alpha())])
    else:par=net.coef.numpy().flatten()
    layout=read(PROD/'layout.json')
    stats=model.sm['stats'];ec=model.te['electric'];cal=model.cal
    fields=dict(temp_scale=stats['scale'],e_mean=stats['mean'],e_std=stats['std'],
        coef=model.sm['S']['coef'],offset=model.sm['S']['offset'],gram=cal['priors'][0]['gram'],
        Q=cal['noise'][0]['full'],R=cal['noise'][0]['R'],b=ec['b'],t=ec['t'],sigma=ec['sigma'],TE=model.te['weights']['TE'])
    p=np.zeros(59016//8)
    for k,z in fields.items():
        i=layout[k]['index'];v=np.ravel(z);p[i:i+len(v)]=v
    return p,par,net,model
def vectors(raw,y):
    return tuple(np.ascontiguousarray(x,dtype=np.float64) for x in (raw,y[:,3],y[0]))
def run(dll,kind,mode,params,vec,timed=False):
    p,other=params
    raw,w,x=vec
    n=len(w)-1
    assert raw.shape==(10*n,7)
    out=np.empty((n,4));times=np.empty(n)
    dll.evaluate(kind,mode,p.ctypes.data,other.ctypes.data,n,raw.ctypes.data,w.ctypes.data,
                 x.ctypes.data if mode==0 else None,out.ctypes.data,times.ctypes.data if timed else None)
    assert np.isfinite(out).all()
    return out,times
def independent(net,model,u,vec):
    raw,w,x=vec
    z=torch.from_numpy(np.ascontiguousarray(u,dtype=float))[None]
    z=net.prepare(z)[0] if isinstance(net,TH) else z[...,:10]
    A,b,_=net.system(z);phi,delta=zoh(A,b)
    v=np.array([x,np.repeat(w[0],4)])
    out=[]
    for f,q,tw in zip(phi[0].numpy(),delta[0].numpy(),w[1:]):
        v=v@f.T+q
        v[1,3]=tw
        out.append(v)
    o,upd=np.stack(out,axis=1)
    return o,upd,model.predict(raw,w)
def summarize(frame,dest):
    table=[];paired=[];pred={}
    draw=np.random.default_rng(48013).integers(49,size=(5000,49))
    keys=['group','scene','arm','model']
    for key,z in frame.groupby(keys):
        stats=[]
        for s,q in z.groupby('seed'):
            q=q.sort_values('pid')
            assert q.pid.tolist()==IDS
            n=q.n.to_numpy();e=q.sq.to_numpy()
            est=np.sqrt(e.sum()/n.sum())
            stats.append([est,np.sqrt(q.four_sq.sum()/(4*n.sum())),q.severe.sum()/q.hot.sum()])
            pred.setdefault(key,[]).append(np.r_[est,np.sqrt(e[draw].sum(1)/n[draw].sum(1))])
        table.append([*key,*np.mean(stats,0)])
    for (g,sc,arm,name),values in pred.items():
        if name!='SP-NODE':continue
        for ref in MODELS[1:]:
            dif=np.mean(values,0)-np.mean(pred[g,sc,arm,ref],0)
            paired.append([g,sc,arm,ref,dif[0],*np.quantile(dif[1:],[.025,.975])])
    for g in 'fr':
        for name in MODELS:
            for arm in 'OWT':
                d=np.mean(pred[g,'reset',arm,name],0)-np.mean(pred[g,'matched',arm,name],0)
                paired.append([g,'reset-minus-matched',arm,name,d[0],*np.quantile(d[1:],[.025,.975])])
    tab=pd.DataFrame(table,columns=keys+['pm','four','rate'])
    tab.to_csv(dest/'accuracy.csv',index=False)
    pd.DataFrame(paired,columns=keys+['delta','lo','hi']).to_csv(dest/'paired.csv',index=False)
    orig=pd.read_csv(ROOT/'artifacts/comparison/summary.csv')
    orig.arm=orig.arm.map({'oracle':'O','TES':'T'})
    joined=tab.merge(orig.dropna(subset='arm'),on=keys,suffixes=('','_archive'))
    assert len(joined)==36
    gaps={k:float((joined[k]-joined[k+'_archive']).abs().max()) for k in ['pm','four','rate']}
    assert max(gaps.values())<1e-6,gaps
    print(tab.round(4).to_string(index=False),flush=True)
    return gaps
def timing(dll,tasks,dest):
    # Untimed complete rollouts have already warmed each case. Interleave entire causal streams.
    tmp=defaultdict(list);records=[]
    rng=np.random.default_rng(48013)
    for rep in range(3):
        for j in rng.permutation(len(tasks)):
            name,mode,params,vec,g,f,s,i=tasks[j]
            _,t=run(dll,MODELS.index(name),mode,params,vec,True)
            tmp[name,mode].append(t)
            records.append([rep,g,f,s,i,name,'OWT'[mode],len(t),*np.quantile(t,[.5,.95]),t.mean(),t.max()])
        print('time repeat',rep+1,flush=True)
    pd.DataFrame(records,columns=['repeat','group','fold','seed','pid','model','arm','n','median_ns','p95_ns','mean_ns','max_ns']).to_csv(dest/'timing_profiles.csv',index=False)
    vals=[];hist=[]
    for (name,mode),parts in tmp.items():
        t=np.concatenate(parts)
        assert len(t)==95498*2*3*(3 if name=='SP-NODE' else 1)
        vals.append([name,'OWT'[mode],len(t),*np.quantile(t/1000,[.5,.95,.99]),t.mean()/1000,t.max()/1000])
        for v,n in zip(*np.unique(t,return_counts=True)):hist.append([name,'OWT'[mode],v,n])
    pd.DataFrame(hist,columns=['model','arm','ns','count']).to_csv(dest/'timing_histogram.csv',index=False)
    t=pd.DataFrame(vals,columns=['model','arm','n','median_us','p95_us','p99_us','mean_us','max_us'])
    t.to_csv(dest/'speed.csv',index=False)
    print(t.round(3).to_string(index=False))
@torch.inference_mode()
def experiment(dll,dest):
    tasks=[];rows=[];curves=defaultdict(list)
    gaps=np.zeros(3);audit=[]
    for name in MODELS:
        for f,fold in SPLITS.items():
            g=f[0]
            for seed in (SEEDS if name=='SP-NODE' else [0]):
                p,par,net,model=pack(name,f,seed)
                assert sorted(model.training_profiles)==sorted(fold['train'])
                assert not set(fold['validation'])&set(model.training_profiles)
                for pos,i in enumerate(fold['validation']):
                    data=enrich(i);sq=defaultdict(list)
                    for j,k,u,y in streams(data):
                        vec=vectors(data['raw'][10*k:10*(k+len(u))],y)
                        res=np.stack([run(dll,MODELS.index(name),m,(p,par),vec)[0] for m in range(3)])
                        if pos==0 and j<=1:
                            ref=independent(net,model,u,vec)
                            err=np.max(abs(res-ref),axis=(1,2))
                            assert err.max()<1e-6,(name,f,i,j,err)
                            gaps=np.maximum(gaps,err)
                            audit.append([name,f,seed,i,j,*err])
                        if not j:
                            full=res
                            for m in range(3):tasks.append((name,m,(p,par),vec,g,f,seed,i))
                        def keep(sc,value):
                            e=value-y[None,1:];hot=(y[1:,0]>=90)
                            for m in range(3):
                                q=e[m];v=q[:,0]
                                sq[sc,m].append([len(v),v@v,(q*q).sum(),hot.sum(),(v[hot]<-5).sum()])
                            if j:curves[g,name,sc].append(e[2,:,0]**2)
                        keep('reset' if j else 'start',res)
                        if j:keep('matched',full[:,k:k+360])
                    for (sc,m),arr in sq.items():
                        rows.append([g,name,seed,'OWT'[m],f,i,sc,*np.sum(arr,0)])
            print(name,f,'audit peak',gaps,flush=True)
    df=pd.DataFrame(rows,columns=list(C)+['fold','pid','scene','n','sq','four_sq','hot','severe'])
    df.to_csv(dest/'profiles.csv',index=False)
    pd.DataFrame(audit,columns=['model','fold','seed','pid','window','O','W','T']).to_csv(dest/'agreement.csv',index=False)
    records=[]
    for (g,name,sc),v in curves.items():
        # Six folds are nested before seeds in the loop. Each combination has five cut points.
        z=np.asarray(v);cur=0;seedparts=defaultdict(list)
        for f,fold in SPLITS.items():
            if not f.startswith(g):continue
            for s in (SEEDS if name=='SP-NODE' else [0]):
                end=cur+5*len(fold['validation']);seedparts[s].append(z[cur:end]);cur=end
        assert cur==len(z)
        seq=np.mean([np.sqrt(np.concatenate(a).reshape(245,30,12).mean((0,2))) for a in seedparts.values()],0)
        for t,value in enumerate(seq):records.append([g,name,sc,t+1,value])
    pd.DataFrame(records,columns=['group','model','scene','minute','pm']).to_csv(dest/'curves.csv',index=False)
    metrics=summarize(df,dest)
    timing(dll,tasks,dest)
    return dict(max_abs_O_W_T=gaps.tolist(),summary_max_error=metrics,tasks=len(tasks))
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    dest=cli.parse_args().out
    dest.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1);verify_source()
    for n in ['scope','protocol']:
        assert sha(HERE/(n+'.md'))==(HERE/(n+'.sha256')).read_text('ascii').strip().lower()
    for path in ['core/lptn.py','spnode/tes.cpp','artifacts/folds/splits.json']:
        assert sha(ROOT/path) in (HERE/'protocol.md').read_text('utf8')
    proc=psutil.Process();allowed=proc.cpu_affinity()
    proc.cpu_affinity([allowed[0]])
    try:
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            dll=compile_kernel(Path(temp))
            try:info=experiment(dll,dest)
            finally:
                import _ctypes
                _ctypes.FreeLibrary(dll._handle)
    finally:proc.cpu_affinity(allowed)
    info.update(cpu=os.environ.get('PROCESSOR_IDENTIFIER'),core=allowed[0],compiler=subprocess.check_output(['g++','--version']).decode().splitlines()[0],
        system=platform.platform(),flags=FLAGS,source={f:sha(HERE/f) for f in ['protocol.md','scope.md','bench.cpp','experiment.py']})
    (dest/'audit.json').write_text(json.dumps(info,indent=2),encoding='utf8')
if __name__=='__main__':main()
