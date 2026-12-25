"""Single-thread isolated measurement. No torch, scipy, training or pandas imports."""
from pathlib import Path
import os,sys,csv,json,platform,winreg
from time import perf_counter_ns as clock,process_time_ns
HERE=Path(__file__).resolve().parent

import psutil
from .runtime import SPNode,np

def write(root,name,rows):
    with (root/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        tab=csv.DictWriter(f,fieldnames=list(rows[0]))
        tab.writeheader();tab.writerows(rows)
def run(root):
    root.mkdir(parents=True,exist_ok=False)
    proc=psutil.Process()
    info=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,psutil=psutil.__version__,
              threads=proc.num_threads(),rss_import=proc.memory_info().rss,
              dll=(HERE/'tes.dll').stat().st_size,logical=psutil.cpu_count(),physical=psutil.cpu_count(False))
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as h:
        info['cpu']=winreg.QueryValueEx(h,'ProcessorNameString')[0]
    folds=HERE.parent/'artifacts'/'folds'
    splits=json.loads((folds/'splits.json').read_bytes())
    rows=[];stages=[];runs=[]
    for f,s in [(f,s) for f in splits for s in (11,22,33)]:
        i=splits[f]['validation'][0]
        ctx=dict(fold=f,seed=s,pid=i)
        tic=clock()
        model=SPNode(folds/f/str(s))
        load=(clock()-tic)/1e3
        if not runs:info.update(rss_model=proc.memory_info().rss,parameters=model.params.nbytes,state=model.size)
        with np.load(HERE.parent/'data'/'processed'/f'profile_{i}.npz') as z:
            raw=np.ascontiguousarray(z['u'],dtype=float)
            w=np.ascontiguousarray(z['y'][::10,3],dtype=float)
        assert len(w)>320
        x=raw.reshape(-1,7)
        tic=clock();online=model.start(x[0],w[0]);init=(clock()-tic)/1e3
        tic=clock();online.step(x[:10],w[1]);cold=(clock()-tic)/1e3
        for k in range(1,20):online.step(x[10*k:10*k+10],w[k+1])
        dur=np.empty(300)
        values=np.empty((300,4))
        for k in range(20,320):
            tic=clock()
            y=online.step(x[10*k:10*k+10],w[k+1])
            dur[k-20]=(clock()-tic)/1e3
            values[k-20]=y
        rows.extend(dict(**ctx,k=k+21,us=d) for k,d in enumerate(dur))
        batch=model.start(x[0],w[0]);batch.advance(x[:200],w[1:21])
        a=x[200:3200];b=w[21:321];out=np.empty((300,16))
        args=(model.params.ctypes.data,batch._state.ctypes.data,300,a.ctypes.data,b.ctypes.data,out.ctypes.data)
        tic=clock();model.lib.tes_run(*args);kernel=(clock()-tic)/300e3
        assert np.array_equal(out[:,4:8],values)
        runs.append(dict(**ctx,load_us=load,init_us=init,first_us=cold,kernel_us=kernel,api_us=dur.mean()))
        for j in range(1,6):
            last=len(w)-1-360
            k=int(np.linspace(min(360,last//2),last,5,dtype=int)[j-1])
            path=root/'bench_snapshot.bin'
            for name,blocks in [('5min',60),('15min',180),('30min',360),('prefix',k)]:
                start=max(0,k-blocks)
                tic=clock()
                stream=model.start(x[10*start],w[start],start)
                stream.advance(x[10*start:10*k],w[start+1:k+1])
                stages.append(dict(**ctx,j=j,method=name,n=k-start,us=(clock()-tic)/1e3))
            tic=clock();stream.save(path);write_us=(clock()-tic)/1e3
            tic=clock();v=model.resume(path,k);read_us=(clock()-tic)/1e3
            assert np.array_equal(v._state,stream._state)
            stages.extend(dict(**ctx,j=j,method=kind,n=0,us=d) for kind,d in [('save',write_us),('restore',read_us)])
            info['snapshot']=path.stat().st_size
            path.unlink()
    mem=proc.memory_info()
    info.update(rss_final=mem.rss,rss_peak=mem.peak_wset,private=mem.private,threads_final=proc.num_threads())
    def profile(vec):
        return dict(n=len(vec),mean=np.mean(vec),median=np.median(vec),p95=np.quantile(vec,.95),
                    p99=np.quantile(vec,.99),maximum=np.max(vec))
    info['us']={'step':profile([d['us'] for d in rows])}
    for k in ('load_us','init_us','first_us','kernel_us'):
        info['us'][k]=profile([d[k] for d in runs])
    for k in ('5min','15min','30min','prefix','save','restore'):
        info['us'][k]=profile([d['us'] for d in stages if d['method']==k])
    write(root,'latency',rows);write(root,'timings',runs);write(root,'history_cost',stages)
    (root/'bench.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps(info,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
