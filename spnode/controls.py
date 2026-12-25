"""Fold-specific controls for the same complete TES measurement budget."""
from .calibrate import batch
from .dataset import ARCHIVE,PROJECT,read,load,SPLITS,np
from .runtime import SPNode

def load_fold(name,fold,seed=None):
    if fold not in SPLITS:raise ValueError(fold)
    if name=='SP-NODE':
        if seed not in (11,22,33):raise ValueError('Choose the requested fold seed: 11, 22 or 33')
        return SPNode(ARCHIVE/fold/str(seed))
    if name not in ('LPTN','SINDy') or seed is not None:raise ValueError('Deterministic LPTN or SINDy')
    return Control(name,fold)

class Control:
    def __init__(self,name,fold):
        a=read(PROJECT/'artifacts'/'comparison'/'calibration'/fold/(name+'.json'))
        assert sorted(a['train'])==sorted(SPLITS[fold]['train'])
        self.training_profiles=tuple(a['train'])
        self.net=load(fold,name,0)
        self.cal={k:[{kk:np.array(vv) if isinstance(vv,list) else vv for kk,vv in entry.items()}
                     for entry in v] for k,v in a['D'].items()}
        self.sm={k:a[k] for k in ('stats','S')}
        self.te=dict(electric=a['electric'],weights={'TE':a['TE']})
    def predict(self,raw,winding):
        raw=np.asarray(raw,dtype=float);w=np.asarray(winding,dtype=float)
        if raw.shape!=(10*(len(w)-1),7) or not np.isfinite(w[0]):raise ValueError('Incomplete input')
        return batch(self.net,self.cal,self.sm,self.te,raw,w)[1][:,4:8].copy()
