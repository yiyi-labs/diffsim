"""Descriptive observability check for fixed SP-NODE fold parameters. No labels or fitting."""
import sys,os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np, pandas as pd, torch
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parents[1]))
from spnode.dataset import SPLITS,SEEDS,verify_source,restarts,data
from spnode.dynamics import frozen_th
from th.model import zoh
@torch.inference_mode()
def audit(dest, every_minute=False):
    torch.set_num_threads(1)
    verify_source()
    stats=[]
    for fold,split in SPLITS.items():
        ids=split['validation']
        pairs=[(i,k) for i in ids for k in restarts(data(i))]
        u=torch.from_numpy(np.stack([data(i)['u'][k:k+360] for i,k in pairs]))
        for seed in SEEDS:
            net,_=frozen_th(fold,seed)
            A,b,_=net.system(net.prepare(u)[0])
            phi,_=zoh(A,b)
            p=np.broadcast_to(np.eye(4)[:,:3],(len(pairs),4,3)).copy()
            obs=[]
            for t,step in enumerate(phi.numpy().transpose(1,0,2,3),1):
                p=step@p; obs.append(p[:,3,:])
                if (t % 12 != 0 if every_minute else t not in (12,60,360)):continue
                for (i,k),mat,m in zip(pairs,np.stack(obs,1),p[:,0,0]):
                    v,J=mat[:,0],mat[:,1:]
                    dif=v-J@np.linalg.lstsq(J,v,rcond=None)[0]
                    dist=np.linalg.norm(dif);base=np.linalg.norm(v)
                    stats.append([fold[0],fold,seed,i,k,t*5,m,base,dist,dist/base,np.linalg.matrix_rank(mat)])
    df=pd.DataFrame(stats,columns=['group','fold','seed','pid','block','seconds','m','magnet_norm','adjusted_norm','fraction','rank'])
    if every_minute:
        assert len(df) == 44100
        original=pd.read_csv(BASE/'results/sensitivity/observability.csv')
        match=df.loc[df.seconds.isin([60,300,1800])].reset_index(drop=True)
        pd.testing.assert_frame_equal(original,match,atol=1e-11,rtol=1e-10)
        assert (df['rank']==3).all()
        med=df.groupby(['group','seed','seconds'])[['m','fraction']].median()
        med.groupby('seconds').mean().to_csv(dest)
        print('44100 matrices, 4410 archive checks passed.')
        return
    assert len(df)==4410
    dest.mkdir(exist_ok=False,parents=True)
    df.to_csv(dest/'observability.csv',index=False)
    s=df.groupby(['group','seconds','seed'])[['m','magnet_norm','adjusted_norm','fraction','rank']].median().groupby(level=[0,1]).mean()
    s.to_csv(dest/'medians.csv')
    print(s.round(6).to_string())
if __name__=='__main__':audit(Path(sys.argv[1]),'--minutes' in sys.argv[2:])
