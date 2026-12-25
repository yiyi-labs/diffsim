"""Compute manuscript cells from the frozen, split-specific evaluation records.

Never pool different partitions as new profiles. Compute a metric within each
partition and take the arithmetic mean of its two estimates for presentation.
"""
import argparse
from pathlib import Path
import re
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ('SP-NODE','LPTN','SINDy')


MAIN_ROWS = [('start','pm5'),('start','pm'),('start','late'),('matched','pm'),('reset','pm'),
             ('start','four'),('matched','four'),('reset','four')]


def intervals():
    """Whole-profile paired percentile intervals for the two differences in each row of Table 3."""
    base=ROOT/'artifacts/comparison'
    rows=pd.read_csv(base/'profiles.csv')
    published=pd.read_csv(base/'paired.csv').set_index(['group','scene','arm','metric','reference'])
    draws=np.random.default_rng(48013).integers(49,size=(5000,49))
    weights=np.vstack([np.ones(49),[np.bincount(draw,minlength=49) for draw in draws]])
    ids=sorted(rows.pid.unique())
    assert len(ids)==49
    checks=[]
    for scene,metric in MAIN_ROWS:
        count={'pm5':'n5','late':'late_n'}.get(metric,'n')
        for g in 'fr':
            subset=rows[(rows.group==g)&(rows.arm=='TES')&(rows.scene==scene)]
            out=dict(group=g,scene=scene,metric=metric)
            pred={}
            for name in MODELS:
                seeds=[]
                for _,part in subset[subset.model==name].groupby('seed'):
                    part=part.sort_values('pid')
                    assert part.pid.tolist()==ids
                    n=part[count].to_numpy()
                    assert part.loc[n>0,metric].notna().all()
                    if metric=='late':
                        assert (n>0).sum()==46 and n.sum()==60756
                    squared=n*part[metric].fillna(0).to_numpy()**2
                    seeds.append(np.sqrt((weights@squared)/(weights@n)))
                pred[name]=np.mean(seeds,axis=0)
                out[name]=pred[name][0]
            for name in MODELS[1:]:
                delta=pred[MODELS[0]]-pred[name]
                lo,hi=np.quantile(delta[1:],[.025,.975])
                if metric!='late':
                    old=published.loc[(g,scene,'TES',metric,name),['delta','low','high']]
                    np.testing.assert_allclose([delta[0],lo,hi],old.to_numpy(float),atol=1e-9,rtol=0)
                out.update({name+'_delta':delta[0], name+'_lo':lo, name+'_hi':hi})
            checks.append(out)
    return pd.DataFrame(checks)


def data():
    base=ROOT/'artifacts'
    def read(p):return pd.read_csv(p)
    raw=read(base/'comparison/summary.csv').set_index(['scene','arm','model','group'])
    history=read(base/'spnode/evidence/history_summary.csv').set_index(['case','group'])
    obs=read(base/'spnode/evidence/TH_summary.csv').set_index(['scene','arm','group'])
    speed=read(HERE/'results/supplement/speed.csv').set_index(['arm','model'])
    extra=read(HERE/'results/supplement/accuracy.csv').set_index(['scene','arm','model','group'])
    def mean(table,key,col):
        return sum(table.loc[(*key,g),col] for g in 'fr')/2
    def model_scores(scene,arm,col):
        return [mean(extra if arm=='W' else raw,(scene,arm,name),col) for name in MODELS]
    main=[]
    for scene,col in MAIN_ROWS:
        scores=model_scores(scene,'TES',col)
        main.append([f'{x:.3f}' for x in scores]+[f'{100*(1-scores[0]/x):+.1f}' for x in scores[1:]])
    replay=[]
    for case in ['0','5','15','30','all']:
        a,b,c=(mean(history,(case,),col) for col in ['pm','rate','fail'])
        replay.append([f'{a:.3f}',f'{100*b:.2f}',f'{100*c:.2f}'])
    compare=[[f'{x:.3f}' for x in model_scores('reset',arm,'pm')]
             for arm in ['oracle','W','open_linear','D_linear','F_linear','TES']]
    anchor=[[f'{mean(obs,("reset",arm),col):.3f}' for col in ('joint0','joint5','pm')]
            for arm in ['TE','TEU','S','TES']]
    costs=[[f'{speed.loc[(arm,name),col]:.1f}' for name in MODELS]
           for arm,col in [('O','median_us'),('T','median_us'),('T','p95_us')]]
    peak_us=[float(speed.loc[('T',name),'max_us']) for name in MODELS]
    costs.extend([[f'{us/1000:.2f}' for us in peak_us],
                  [f'{100*us/5_000_000:.3f}' for us in peak_us]])
    risks=[[f'{100*x:.2f}' for x in model_scores('reset','TES',key)] for key in ['rate','fail']]
    return dict(main=main,replay=replay,kalman=compare,anchor=anchor,risk=risks,speed=costs)


def export(dest):
    """Printed cells in machine-readable UTF-8 files, with explicit units."""
    dest.mkdir(exist_ok=True,parents=True)
    meta={
        "main":(3,"quantity_scene",["pm_first5","pm_full","pm_after60","pm_matched","pm_reset",
                  "four_full","four_matched","four_reset"],[m+"_C" for m in MODELS]+["reduction_vs_LPTN_pct","reduction_vs_SINDy_pct"]),
        "replay":(4,"history",["none","up_to_5min","up_to_15min","up_to_30min","full"],
                         ["pm_RMSE_C","severe_pct","unconfirmed_pct"]),
        "kalman":(5,"start_update",["true_open","equal_overwrite","linear_open","constant_Q","dynamic_Q","complete"],[m+"_C" for m in MODELS]),
        "anchor":(6,"initial_readout",["linear_fusion","joint_fusion","anchored","anchored_fusion"],
                         ["yoke_teeth_start_C","yoke_teeth_5min_C","pm_30min_C"]),
        "risk":(7,"measure",["severe_pct","unconfirmed_pct"],list(MODELS)),
        "speed":(8,"measure",["open_median_us","full_median_us","full_p95_us","full_max_ms","full_max_share_pct"],list(MODELS))
    }
    for key,rows in data().items():
        n,unit,labels,cols=meta[key]
        df=pd.DataFrame(rows,index=labels,columns=cols)
        df.index.name=unit
        df.to_csv(dest/f"table{n}_{key}.csv")
    text=(HERE.parent/'main.tex').read_text("utf8")
    for num,label in [(1,'paradigm'),(2,'net')]:
        block=text.split(r'\label{tab:'+label+'}')[1].split(r'\toprule')[1].split(r'\bottomrule')[0]
        rows=[]
        for line in block.splitlines():
            if '&' not in line:continue
            cells=[a.strip().replace('$','').replace(r'\to','→').replace(r'\tanh','tanh')
                   for a in line.split(r'\\')[0].split('&')]
            rows.append(cells)
        if num==2:
            for row in rows[1:]:row[-1]=row[-1].replace(',','')
            assert sum(int(r[-1]) for r in rows[1:-1])==int(rows[-1][-1])==7217
        pd.DataFrame(rows[1:],columns=rows[0]).to_csv(dest/f'table{num}_{label}.csv',index=False)


def main(update=False):
    src=HERE.parent/'main.tex'
    text=src.read_text(encoding='utf8')
    count=0
    for tag,rows in data().items():
        i=text.index(r'\label{tab:'+tag+'}')
        i=text.index(r'\begin{tabular*}',i)
        j=text.index(r'\end{tabular*}',i)
        expected=[x for row in rows for x in row]
        pattern=r'(?<![\d.])[+-]?[0-9]+\.[0-9]+(?![\d.])'
        actual=re.findall(pattern,text[i:j])
        assert len(expected)==len(actual),(tag,actual,expected)
        count+=len(actual)
        if update:
            it=iter(expected)
            text=text[:i]+re.sub(pattern,lambda m:next(it),text[i:j])+text[j:]
        else:
            assert actual==expected,(tag,actual,expected)
    if update:
        src.write_text(text,encoding='utf8')
    print('verified',count,'entries across six numerical tables')
    return count


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--update',action='store_true')
    parser.add_argument('--intervals',type=Path,help='Save the whole-profile bootstrap results')
    parser.add_argument('--export',type=Path,help='CSV files for Tables 1 through 8')
    args=parser.parse_args()
    if args.intervals:
        args.intervals.parent.mkdir(exist_ok=True,parents=True)
        intervals().to_csv(args.intervals,index=False)
    main(args.update)
    if args.export:export(args.export)
