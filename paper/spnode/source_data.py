"""Display data from archived folds, without fitting. See display_plan.md."""
import experiment as ex
import _ctypes
import sys
import tempfile
import torch
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REF = HERE/'results/supplement'
NAMES = ex.MODELS
IDS = sorted(ex.IDS)
CUTS = np.array([0,5,15,30,60],int)
TRACKS = ['matched','reset']


@torch.inference_mode()
def collect(kernel):
    out=[]
    for name in NAMES:
        for fold,d in ex.SPLITS.items():
            for seed in (ex.SEEDS if name==NAMES[0] else [0]):
                a,b,_,model = ex.pack(name,fold,seed)
                assert sorted(model.training_profiles)==sorted(d['train'])
                for pid in d['validation']:
                    p=ex.enrich(pid)
                    per_record={c:[] for c in TRACKS}
                    for idx,k,u,y in ex.streams(p):
                        vec=ex.vectors(p['raw'][10*k:10*(k+len(u))],y)
                        pm=ex.run(kernel,NAMES.index(name),2,(a,b),vec)[0][:,0]
                        if not idx:
                            full=pm
                            sq=(pm-y[1:,0])**2
                            if len(pm)>720:
                                for l,r in zip(CUTS[:-1],CUTS[1:]):
                                    out.append([pid,fold,seed,name,'continuous',l,r,12*(r-l),sq[l*12:r*12].sum()])
                        else:
                            for key,v in zip(TRACKS,[full[k:k+360],pm]):
                                per_record[key].append(((v-y[1:,0])**2).reshape(30,12).sum(1))
                    for key in TRACKS:
                        assert len(per_record[key])==5
                        for t,v in enumerate(np.sum(per_record[key],0)):
                            out.append([pid,fold,seed,name,key,t,t+1,60,v])
        print('replayed',name,flush=True)
    return pd.DataFrame(out,columns=['pid','fold','seed','model','condition','begin_min','end_min','n','sse_C2'])


def summarize(raw,dest):
    """All records carry the same denominator within a time/condition cell."""
    orig=pd.read_csv(REF/'curves.csv').set_index(['group','scene','model','minute']).pm
    raw['partition']=raw.fold.str[0]
    counts={}
    for m in (46,49):
        idx=np.random.default_rng(48013).integers(m,size=(5000,m))
        counts[m]=np.vstack([np.ones(m),[np.bincount(ix,minlength=m) for ix in idx]])
    ref=pd.read_csv(ex.ROOT/'artifacts/comparison/profiles.csv')
    long=sorted(ref[(ref.scene=='start')&(ref.late_n>0)].pid.unique())
    assert len(long)==46
    checks=[]
    result=[]
    paired=[]
    for (scene,l,r),slice_ in raw.groupby(['condition','begin_min','end_min']):
        target=long if scene=='continuous' else IDS
        weights=counts[len(target)]
        estimates={}
        for name in NAMES:
            groups=[]
            for g in 'fr':
                values=[]
                part=slice_[(slice_.model==name)&(slice_.partition==g)]
                for _,z in part.groupby('seed'):
                    z=z.sort_values('pid')
                    assert z.pid.tolist()==target and z.n.nunique()==1
                    n=z.n.iloc[0]
                    values.append(np.sqrt(weights@z.sse_C2.to_numpy()/(n*len(target))))
                assert len(values)==(3 if name==NAMES[0] else 1)
                a=np.mean(values,0)
                if scene in TRACKS:
                    checks.append(abs(a[0]-orig.loc[g,scene,name,r]))
                groups.append(a)
            estimates[name]=np.mean(groups,0)
            vec=estimates[name]
            result.append([scene,l,r,name,len(target),len(target)*n,vec[0],*np.quantile(vec[1:],[.025,.975])])
        test=[scene,l,r]
        for name in NAMES[1:]:
            vec=estimates[NAMES[0]]-estimates[name]
            test.extend([vec[0],*np.quantile(vec[1:],[.025,.975])])
        paired.append(test)
    assert len(checks)==360 and max(checks)<1e-8
    print('360 minute checks, maximum absolute difference',max(checks))
    fields=['condition','begin_min','end_min']
    point=pd.DataFrame(result,columns=fields+['model','records','endpoints','RMSE_C','low_C','high_C'])
    point[point.condition=='continuous'].to_csv(dest/'fig4_first_hour.csv',index=False)
    point[point.condition!='continuous'].to_csv(dest/'fig5_history.csv',index=False)
    paired=pd.DataFrame(paired,columns=fields+[m+'_'+suffix for m in NAMES[1:] for suffix in ('diff_C','low_C','high_C')])
    paired.to_csv(dest/'paired_intervals.csv',index=False)
    print(point[(point.condition=='continuous')|point.end_min.isin([1,30])].round(4).to_string(index=False))
    print(paired[(paired.condition=='continuous')|paired.end_min.isin([1,30])].round(4).to_string(index=False))


def open_loop(dest):
    z=pd.read_csv(REF/'profiles.csv')
    z=z[(z.arm=='O')&(z.scene=='start')].copy()
    z['rmse_C']=np.sqrt(z.sq/z.n)
    table=z.groupby(['pid','model']).rmse_C.mean().unstack()[NAMES]
    assert table.index.tolist()==IDS
    table.to_csv(dest/'fig3_records.csv')
    t=pd.read_csv(HERE/'results/course/forecast.csv')
    res=t[['pid','seconds']].copy()
    for m in NAMES:
        res[m]=(t['f_'+m+'_pm']+t['r_'+m+'_pm'])/2-t.pm
    res.to_csv(dest/'fig3_error.csv',index=False)


def main(dest):
    torch.set_num_threads(1)
    ex.verify_source()
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        dll=ex.compile_kernel(Path(temp))
        try: raw=collect(dll)
        finally:_ctypes.FreeLibrary(dll._handle)
    raw.to_csv(dest/'record_sse.csv',index=False)
    summarize(raw,dest)
    open_loop(dest)

if __name__=='__main__':main(Path(sys.argv[1]))

