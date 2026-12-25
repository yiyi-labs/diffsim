"""Update the course paper's forecast, conductance, reciprocity and pole analyses."""
import os,sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
import torch,numpy as np,pandas as pd
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parents[1]))
from spnode.dataset import IDS,SEEDS,SPLITS,verify_source,enrich,load
from th.model import zoh,scan
from spnode.controls import load_fold
from core.sindy import terms
@torch.inference_mode()
def main(dest):
    verify_source();torch.set_num_threads(1)
    dest.mkdir(exist_ok=False,parents=True)
    # Select once by variation of block-mean mechanical speed, using no labels or errors.
    def score(i):
        p=enrich(i)
        v=p['raw'][:len(p['u'])*10,4].reshape(-1,10).mean(1)
        return float(np.abs(np.diff(v)).mean())
    i=max(IDS,key=score)
    pd.DataFrame([(j,score(j)) for j in IDS],columns=['pid','mean_absolute_speed_change_rpm']).to_csv(dest/'selection.csv',index=False)
    p=enrich(i);u=p['u'];y=p['y'];x=torch.tensor(u)[None]
    traj=dict(pid=i,seconds=np.arange(1,len(y))*5,current=100*np.sqrt(u[:,2]),speed=u[:,3],pm=y[1:,0],winding=y[1:,3])
    for g in 'fr':
        f=next(f for f,d in SPLITS.items() if f[0]==g and i in d['validation'])
        for name in ['SP-NODE','LPTN','SINDy']:
            preds=[]
            for seed in (SEEDS if name=='SP-NODE' else [0]):
                m=load(f,'TH' if seed else name,seed)
                A,b,_=m.system(m.prepare(x)[0] if seed else x[...,:10])
                preds.append(scan(*zoh(A,b),torch.tensor(y[:1]))[0,1:].numpy())
            for idx,k in [(0,'pm'),(3,'winding')]:traj[g+'_'+name+'_'+k]=np.mean(preds,axis=0)[:,idx]
    pd.DataFrame(traj).to_csv(dest/'forecast.csv',index=False)
    print('profile',i,len(u),'blocks')
    rates=[];links=[];crit=[]
    for f,split in SPLITS.items():
        for seed in SEEDS:
            m=load(f,'TH',seed)
            for j in split['validation']:
                v=torch.from_numpy(enrich(j)['u'])[None]
                a=m.prepare(v)[0]
                _,c,_,_=m.coefficients(a)
                rates.append(np.column_stack([np.repeat(f[0]=='r',len(v[0])),np.repeat(seed,len(v[0])),v[0,:,3],c[0].numpy()*3600]))
        sn=load(f,'SINDy',0)
        adj=np.zeros((4,4),int)
        for j in range(4):
            for coeff,(_,k,l,mod,_) in zip(sn.coef[j],terms(j)):
                if k=='diff' and isinstance(l,int) and coeff!=0:adj[j,l]=1
        for j in range(4):
            for k in range(j+1,4):links.append([f,j,k,adj[j,k],adj[k,j],int(adj[j,k]!=adj[k,j])])
        lpt=load(f,'LPTN',0)
        X=torch.zeros(121,10,dtype=torch.float64)
        X[:,3]=torch.linspace(0,6,121,dtype=torch.float64)
        A,b,C=lpt.system(X)
        K=-C[:,None]*A
        ic=(lpt.alpha()*lpt.params()['a_cu']*torch.linalg.inv(K)[:,3,3]).rsqrt()
        # The determinant zero belongs to the fitted ODE, not a hardware limit.
        for n,j in zip(X[:,3],ic):crit.append([f,float(n),float(j)])
    df=pd.DataFrame(np.concatenate(rates),columns=['g','seed','speed','py','pt','pw','yt','yw','tw'])
    df['bin']=np.floor(2*df.speed)/2+.25
    cols=['py','pt','pw','yt','yw','tw']
    bins=df.groupby(['g','seed','bin'])
    agg=bins[cols].median().groupby(level=[0,2]).mean().reset_index()
    agg['count']=bins.size().groupby(level=[0,2]).mean().values
    agg.to_csv(dest/'conductance.csv',index=False)
    graph=pd.DataFrame(links,columns=['fold','node_a','node_b','a_from_b','b_from_a','one_way'])
    graph.to_csv(dest/'links.csv',index=False)
    print('one-way',graph.groupby('fold').one_way.sum().to_dict())
    poles=pd.DataFrame(crit,columns=['fold','speed','normalized_current'])
    poles.to_csv(dest/'poles.csv',index=False)
    print(poles.groupby('fold').normalized_current.agg(['min','max']).round(2))
    print(agg[agg.g==0].round(2).head(13).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
