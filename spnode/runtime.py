"""SP-NODE inference. The TH dynamics and the complete TES readout share one binary."""
import ctypes as ct
from hashlib import sha256
import json
import struct
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
DEFAULT=HERE.parent/'artifacts'/'spnode'
HEADER=struct.Struct('<8sQ32s')
MAGIC=b'TES-v4-1'
def digest(b):return sha256(b).digest()
def vector(x,shape):
    x=np.ascontiguousarray(x,dtype=np.float64)
    if x.shape!=shape or not np.isfinite(x).all():
        raise ValueError(f'expected finite raw data of shape {shape}')
    return x

class SPNode:
    name='SP-NODE'
    def __init__(self,root=DEFAULT):
        root=Path(root).resolve()
        meta=json.loads((root/'model.json').read_bytes())
        key=meta['key']
        b=(root/meta['weights']).read_bytes()
        if digest(b).hex()!=meta['sha'] or meta['abi'].encode()!=MAGIC:
            raise ValueError('SP-NODE parameter mismatch')
        self.dynamics_sha=meta['dynamics']
        self.training_profiles=tuple(meta['train'])
        self.parameter_sha=meta['sha']
        self.fingerprint=digest(MAGIC+key.encode()+digest(b))
        self.params=np.frombuffer(b,dtype='<f8')
        self.lib=ct.CDLL(str(HERE/'tes.dll'))
        ptr=ct.c_void_p
        self.lib.tes_run.argtypes=[ptr,ptr,ct.c_int,ptr,ptr,ptr]
        self.lib.tes_init.argtypes=[ptr,ptr,ptr,ct.c_double]
        self.lib.tes_run.restype=self.lib.tes_init.restype=None
        self.size=self.lib.tes_state()
        if self.lib.tes_size()!=len(b) or self.size!=376:
            raise ValueError('incompatible TES binary layout')

    def predict(self,raw,winding):
        """Return n posteriors for n complete intervals and n+1 winding edges."""
        stream=self.start(raw[0],winding[0])
        return stream.advance(raw,winding[1:])[:,4:8].copy()

    def start(self,first,tw,block=0):
        """Initial row also belongs to the first interval. block is a 5 s index."""
        x=vector(first,(7,))
        if not np.isfinite(tw) or block<0:raise ValueError('t0 requires winding and a block number')
        state=np.empty(self.size//8)
        self.lib.tes_init(self.params.ctypes.data,state.ctypes.data,x.ctypes.data,float(tw))
        return Stream(self,state,int(block))

    def resume(self,filename,block):
        """Caller supplies the actual next block number. Gaps require new initialization."""
        blob=Path(filename).read_bytes()
        body,checksum=blob[:-32],blob[-32:]
        if len(body)!=HEADER.size+self.size or digest(body)!=checksum:
            raise ValueError('invalid snapshot')
        magic,k,fp=HEADER.unpack_from(body)
        if (magic,k,fp)!=(MAGIC,block,self.fingerprint):
            raise ValueError('wrong model or discontinuous clock')
        return Stream(self,np.frombuffer(body,dtype='<f8',offset=HEADER.size).copy(),k)

class Stream:
    def __init__(self,model,state,block):
        self.model=model
        self._state=state
        self.block=block

    @property
    def physical(self):
        return self._state[:4].copy()

    def save(self,filename):
        """Complete at a block boundary. Does not contain a partially sampled interval."""
        body=HEADER.pack(MAGIC,self.block,self.model.fingerprint)+self._state.tobytes()
        path=Path(filename)
        tmp=path.with_suffix(path.suffix+'.new')
        tmp.write_bytes(body+digest(body))
        tmp.replace(path)

    def advance(self,raw,winding):
        """Rows of 16 values. 0:4 prior, 4:8 TES, 8:12 physical, 12:16 S/e/m/open PM."""
        w=np.ascontiguousarray(winding,dtype=np.float64)
        if w.ndim!=1 or np.isinf(w).any():raise ValueError('use NaN for a missing winding endpoint')
        x=vector(raw,(10*len(w),7))
        out=np.empty((len(w),16))
        self.model.lib.tes_run(self.model.params.ctypes.data,self._state.ctypes.data,len(w),
                               x.ctypes.data,w.ctypes.data,out.ctypes.data)
        self.block+=len(w)
        return out

    def step(self,raw,tw_right):
        """Ten 2 Hz rows and the right-edge winding. Returns PM, yoke, tooth, winding."""
        return self.advance(raw,[tw_right])[0,4:8].copy()
