"""Re-run all engineering checks without saving trajectory caches."""
from .calibrate import *
from .metrics import windows,pool
from .runtime import SPNode
from tempfile import TemporaryDirectory
def gap(x,y):
    z=float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
    assert z<1e-7,z
    return z
def reject(model,path,block):
    try:model.resume(path,block)
    except ValueError:return True
    return False


def test(folder):
    verify_source()
    net=thermal();model=SPNode()
    P=read(PROD/'D.json')
    sm=read(PROD/'s.json')['model']
    te=read(PROD/'te.json')
    cal=dict(priors=[dict(scale=np.ones(2),coef=np.zeros((3,3)),gram=np.array(P['P0'])[:3,:3])],
             noise=[dict(R=P['R'],full=np.array(P['Q']))])
    # The thermal-only initialization is overwritten by S before every rollout.
    assert pack(net,cal,sm,te)==(PROD/'full_TH11.bin').read_bytes()
    obj=.02/3*(np.sum(np.array(sm['S']['coef'])[3:]**2)+2*np.sum(np.array(sm['S']['offset'])[3:]**2))
    cases0=[];metrics=[];err={};hots={};snapshots=[]
    prior=SPNode(ARCHIVE/'f0'/'11')
    assert model.fingerprint!=prior.fingerprint
    def score(scene,i,j,k,y,v):
        dif=v[:,4:8]-y[1:]
        h=y[1:,0]>=90
        err[scene,i,j]=dif[:,0].copy()
        hots[scene,i,j]=h
        metrics.append(dict(scene=scene,pid=i,j=j,block=k,prior=rms(v[:,0]-y[1:,0]),**windows(dif[None],h)[0]))
    for i in IDS:
        p=enrich(i)
        for j,k,u,y in streams(p):
            raw=p['raw'][10*k:10*(k+len(u))]
            w=y[:,3]
            x,target,r=batch(net,cal,sm,te,raw,w)
            live=model.start(raw[0],w[0],k)
            start=gap(live.physical,x)
            seq=np.stack([live.step(raw[10*l:10*l+10],tw) for l,tw in enumerate(w[1:])])
            v=model.start(raw[0],w[0],k).advance(raw,w[1:])
            assert np.array_equal(v[:,4:8],seq) and live.block==k+len(u)
            refgap=gap(v[:,:13],target)
            # Sensor loss on every recording and restart, bounded by the first 180 blocks.
            tw=w[:181].copy();tw[9:21]=np.nan;tw[61:121]=np.nan;tw[131::7]=np.nan
            test=model.start(raw[0],tw[0],k).advance(raw[:1800],tw[1:])
            missing=gap(test[:,:13],batch(net,cal,sm,te,raw[:1800],tw)[1])
            idx=np.isnan(tw[1:])
            assert np.array_equal(test[idx,:4],test[idx,8:12])
            changed=raw[:1800].copy();changed[600:,2:4]+=5
            w2=w[:181].copy();w2[61:]+=2
            alt=model.start(changed[0],w2[0]).advance(changed,w2[1:])
            assert np.array_equal(alt[:60],v[:60]) and not np.array_equal(alt[60],v[60])
            w2=w[:181].copy();w2[60]+=2.
            alt=model.start(raw[0],w2[0]).advance(raw[:1800],w2[1:])
            assert np.array_equal(alt[59,:4],v[59,:4]) and alt[59,7]!=v[59,7]
            # S uses PM before TE. The offset is penalized for two stator channels.
            e=(v[:360,12]-y[1:361,0])**2
            obj+=((np.sum((x[:3]-y[0,:3])**2)+2*r*r)/9+(e.mean()+e[:60].mean())/3)*(.1 if j else .5)/49
            cases0.append(dict(pid=i,j=j,block=k,n=len(u),t0=start,reference=refgap,pm=gap(seq[:,0],target[:,4]),
                         missing=missing,missing_count=int(idx.sum()),prefix=True,prior_causal=True,single_step=True))
            score('reset' if j else 'start',i,j,k,y,v)
            if not j:
                full=v;cont=model.start(raw[0],w[0])
                continue
            score('matched',i,j,k,y,full[k:k+360])
            low=cont.block
            part=cont.advance(p['raw'][10*low:10*k],p['y'][low+1:k+1,3])
            assert np.array_equal(part,full[low:k])
            file=folder/'block.bin'
            cont.save(file)
            restored=model.resume(file,k)
            assert np.array_equal(restored._state,cont._state)
            assert reject(prior,file,k) and reject(model,file,k+1)
            after=restored.advance(raw,w[1:])
            replay=model.start(p['raw'][0],p['y'][0,3])
            past=replay.advance(p['raw'][:10*k],p['y'][1:k+1,3])
            assert np.array_equal(past,full[:k]) and np.array_equal(replay._state,cont._state)
            repeated=replay.advance(raw,w[1:])
            assert np.array_equal(after,full[k:k+360]) and np.array_equal(after,repeated)
            snapshots.append(dict(pid=i,j=j,block=k,n=360,bytes=file.stat().st_size,sha=sha(file),
                    resume=gap(after,full[k:k+360]),replay=gap(repeated,full[k:k+360]),wrong_clock=True,wrong_pack=True))
            low=max(k-360,0)
            recent=model.start(p['raw'][10*low],p['y'][low,3],low)
            recent.advance(p['raw'][10*low:10*k],p['y'][low+1:k+1,3])
            score('replay30',i,j,k,y,recent.advance(raw,w[1:]))

    proof=dict(S_gap=gap(obj,sm['S']['objective']))
    assert len(cases0)==294 and len(snapshots)==245
    ref=pd.read_csv(PROD/'checks/windows.csv')
    fresh=pd.DataFrame(metrics)
    for k in ('pid','j','block','hot','severe','confirm','fail'):
        assert np.array_equal(ref[k],fresh[k])
    np.testing.assert_allclose(ref[['prior','pm','four','pm5','pm30']],fresh[['prior','pm','four','pm5','pm30']],atol=1e-7,rtol=0)
    c=pd.DataFrame(cases0)
    proof.update(records=len(IDS),episodes=len(cases0),steps=int(c.n.sum()),max_gap=c.reference.max(),pm_gap=c.pm.max(),
       missing_gap=c.missing.max(),snapshot_count=len(snapshots),snapshot_steps=360*len(snapshots),resume_gap=0,replay_gap=0)
    assert proof['steps']==183698
    print('Audit',proof)

def main():
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=PROJECT) as tmp:
        test(Path(tmp))
if __name__=='__main__':main()
