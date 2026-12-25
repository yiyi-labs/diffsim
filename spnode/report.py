"""Independent fair-comparison audit and paper tables, using only development records."""
import argparse
from .dataset import *
from .controls import load_fold
from .compare import ARMS,CONTEXT,NAMES

SCENES={'start':'首启连续全程','matched':'同窗保留历史','reset':'无历史重启'}
LABELS={'oracle':'真实四温开环','open_linear':'未知初温开环','D_linear':'固定全 Q','F_linear':'物理动态 Q','TES':'完整 TES'}
MODELS=('SP-NODE','LPTN','SINDy')

def check_folds(d):
    align=['n','n5','n30','hot','late_n','episodes']
    assert not d.duplicated(['group','model','seed','scene','arm','pid']).any()
    assert d.groupby(['group','scene','pid'])[align].nunique().to_numpy().max()==1
    assert len(d)==49*2*5*3*5
    byid=d.groupby(['group','scene','pid']).first()
    for pid in IDS:
        p=enrich(pid)
        for sc in CONTEXT:
            y=np.concatenate([y[1:,0] for j,k,u,y in streams(p) if bool(j)==(sc!='start')])
            for g in 'fr':
                r=byid.loc[g,sc,pid]
                assert r.n==len(y) and r.hot==int((y>=90).sum())
                assert r.episodes==(1 if sc=='start' else 5)
    folds=[]
    for f,split in SPLITS.items():
        ids=sorted(split['train']);held=sorted(split['validation'])
        v=d[d.fold==f]
        assert sorted(v.pid.unique())==held
        for name in MODELS:
            for s in (SEEDS if name=='SP-NODE' else (None,)):
                net=load_fold(name,f,s)
                assert sorted(net.training_profiles)==ids
                sub=v[(v.model==name)&(v.seed==(s or 0))]
                assert len(sub)==len(held)*len(ARMS)*len(CONTEXT)
                assert sorted(sub.pid.unique())==held
                # First PID in the preserved fold order, never chosen by its score.
                i=split['validation'][0];p=enrich(i);y=p['y']
                val=net.predict(p['raw'][:10*(len(y)-1)],y[:,3])
                row=sub[(sub.scene=='start')&(sub.pid==i)&(sub.arm=='TES')].iloc[0]
                gap=abs(rms(val[:,0]-y[1:,0])-row.pm)
                assert gap<1e-7
                folds.append(dict(fold=f,model=name,seed=s or 0,train=len(ids),held=len(held),
                    overlap=len(set(ids)&set(held)),first_pid=i,api_gap=gap))
    return folds

def influence(df):
    """Delete one evaluation profile at a time. Keep the original fits and seed weights."""
    rows=[]
    for (g,sc),block in df[df.arm=='TES'].groupby(['group','scene']):
        scores={}
        for name,m in block.groupby('model'):
            seeds=[]
            for _,s in m.groupby('seed'):
                q=s.sort_values('pid')
                assert q.pid.tolist()==IDS
                n,h,k,pm=[q[c].to_numpy() for c in ('n','hot','severe','pm')]
                left=n.sum()-n
                sq=n*pm**2
                assert (left>0).all() and (h.sum()>h).all()
                seeds.append(np.stack([pm,np.sqrt((sq.sum()-sq)/left),
                    100*(k.sum()-k)/(h.sum()-h),100*k/h.sum()]))
            scores[name]=np.mean(seeds,axis=0)
        a=scores['SP-NODE']
        for name in MODELS[1:]:
            b=scores[name]
            for j,pid in enumerate(IDS):
                rows.append(dict(划分=g,场景=SCENES[sc],参照=name,工况=pid,
                    本条端点=n[j],本条高温端点=h[j],本条磁体RMSE差=a[0,j]-b[0,j],
                    剔除后磁体RMSE差=a[1,j]-b[1,j],剔除后低估率差百分点=a[2,j]-b[2,j],
                    剔除后SP低估百分比=a[2,j],剔除后参照低估百分比=b[2,j],
                    本条对SP总低估率贡献百分点=a[3,j],本条对参照总低估率贡献百分点=b[3,j]))
    return pd.DataFrame(rows)

def report(source,dest):
    verify_source()
    dest.mkdir(parents=True,exist_ok=False)
    df,summary,paired=[pd.read_csv(source/(k+'.csv')) for k in ('profiles','summary','paired')]
    assert len(summary)==90 and len(paired)==360
    checks=check_folds(df)
    outcsv(dest/'fold_check.csv',checks)
    outcsv(dest/'工况敏感性.csv',influence(df))
    summary=summary.set_index(['group','scene','arm','model'])
    paired=paired.set_index(['group','scene','arm','metric','reference'])
    rng=np.random.default_rng(48013);draw=rng.integers(49,size=(5000,49))
    macro=[];contrasts=[];tables=[];gap=0.
    tex=[r'% Requires booktabs. Development records only. PM RMSE in degrees Celsius.',
         r'\begin{tabular}{llrrr}',r'\toprule',r'Split & Scenario & SP-NODE & LPTN & SINDy \\',r'\midrule']
    for g in 'fr':
        for sc in CONTEXT:
            cached={}
            for arm in ARMS:
                for model in MODELS:
                    row=summary.loc[g,sc,arm,model]
                    d=df[(df.group==g)&(df.scene==sc)&(df.arm==arm)&(df.model==model)]
                    parts=[];seeds=[]
                    for seed,t in d.groupby('seed'):
                        t=t.sort_values('pid')
                        assert t.pid.tolist()==IDS
                        n=t.n.to_numpy();ss=n*t.pm.to_numpy()**2
                        seeds.append(np.sqrt(ss.sum()/n.sum()))
                        parts.append(np.sqrt(ss[draw].sum(1)/n[draw].sum(1)))
                    boot=np.mean(parts,axis=0);lo,hi=np.quantile(boot,[.025,.975])
                    assert abs(np.mean(seeds)-row.pm)<1e-8
                    cached[model,arm]=boot,np.array(seeds)
                    tables.append(dict(划分=g,场景=SCENES[sc],方法=LABELS[arm],模型=model,工况=49,窗口=int(row.episodes),
                         端点=int(row.n),磁体RMSE=row.pm,下界=lo,上界=hi,工况宏平均=row.pm_macro,最差百分之二十=row.pm_worst20,
                         四节点RMSE=row.four,绝对误差P99=row.p99,高温端点=int(row.hot),严重低估百分比=100*row.rate,
                         严重过估百分比=100*row.over_rate,确认中位秒=row.confirm,未确认百分比=100*row.fail))
                for name in MODELS[1:]:
                    x,a=cached['SP-NODE',arm];y,b=cached[name,arm]
                    delta=x-y
                    lo,hi=np.quantile(delta,[.025,.975])
                    z=paired.loc[g,sc,arm,'pm',name]
                    gap=max(gap,abs(lo-z.low),abs(hi-z.high),abs(np.mean(a-b)-z.delta))
                    assert z.valid==5000
                    contrasts.append(dict(划分=g,场景=SCENES[sc],方法=LABELS[arm],参照=name,差值=z.delta,下界=lo,上界=hi,
                       种子11=a[0]-b[0],种子22=a[1]-b[0],种子33=a[2]-b[0],各种子均降低=bool(np.all(a<b[0]))))
            for name in MODELS:
                x,a=cached[name,'TES'];y,b=cached[name,'D_linear']
                lo,hi=np.quantile(x-y,[.025,.975])
                macro.append(dict(划分=g,场景=SCENES[sc],模型=name,完整TES减固定Q=np.mean(a-b),下界=lo,上界=hi))
            fields=[g,dict(start='Continuous',matched='Matched',reset='Reset')[sc]]
            fields.extend(f"{summary.loc[(g,sc,'TES',m),'pm']:.4f}" for m in MODELS)
            tex.append(' & '.join(fields)+r' \\')
    assert gap<1e-8
    tex.extend([r'\bottomrule',r'\end{tabular}'])
    (dest/'tes_pm.tex').write_text('\n'.join(tex)+'\n',encoding='utf8')
    for file,rows in [('三模型指标',tables),('磁体配对差',contrasts),('读出消融',macro)]:
        outcsv(dest/(file+'.csv'),pd.DataFrame(rows).round(7))
    print('No fold overlap. All counts and sensor clocks match. API max RMSE gap',max(x['api_gap'] for x in checks))
    print('Independent whole-profile bootstrap max difference',gap)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    report(args.source,args.destination)
