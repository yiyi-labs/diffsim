"""Recalibrate S + TE with the same development flow, independent of old experiment trees."""
from .dataset import *
from .electric import flow,observed,design,solve,electrical_fit,toarrays
from . import initial as sfit
from .runtime import SPNode

def calibrate_te(net,mom,ids):
    # Original v2 fit, restricted to the TE arm. No S states or external labels here.
    rows=[];G=np.zeros((4,4));h=np.zeros(4);loss=0.
    for part in range(3):
        held=ids[part::3]
        train=[i for i in ids if i not in held]
        cal=en.fit([data(i) for i in train],[mom[i] for i in train])
        ec=electrical_fit(train)
        for i in held:
            p=enrich(i)
            for j,k,u,y in streams(p):
                tr=flow(net,u)
                o,d=[observed(cal,tr,p['boundary'][k],y[:,3],a)[:,4] for a in ('open_linear',D)]
                raw=p['raw'][10*k:10*(k+len(u))]
                X=design(ec,cal,raw,y[1:,3],tr,o,d)
                r=y[1:,0]-d
                w=np.full(len(u),1/(len(u)*(5 if j else 1)))
                if not j:w[:360]+=1/360
                w/=3*len(ids)
                G+=(X.T*w)@X
                h+=X.T@(w*r)
                loss+=w@r**2
                rows.append(dict(pid=i,fold=part,j=j,block=k,n=len(u),weight=w.sum(),D=rms(r)))
    assert len(rows)==6*len(ids) and abs(sum(r['weight'] for r in rows)-1)<1e-10
    x,gap=solve(G,h)
    ec=electrical_fit(ids)
    fit=dict(train=ids,electric=ec,weights=dict(TE=x),baseline_objective=loss,
         gram=G,rhs=h,optimality_gap=gap,objective=loss+x@G@x-2*h@x,formula='D_linear and open_linear, v2')
    return fit,rows

def pack(net,cal,model,te):
    layout=read(PROD/'layout.json')
    fields={k:t.numpy() for k,t in net.state_dict().items() if k!='inc'}
    stats=model['stats'];ec=te['electric']
    fields.update(temp_scale=stats['scale'],e_mean=stats['mean'],e_std=stats['std'],
        coef=model['S']['coef'],offset=model['S']['offset'],gram=cal['priors'][0]['gram'],
        Q=cal['noise'][0]['full'],R=cal['noise'][0]['R'],b=ec['b'],t=ec['t'],sigma=ec['sigma'],TE=te['weights']['TE'])
    assert set(fields)==set(layout)
    blob=bytearray()
    for k,spec in sorted(layout.items(),key=lambda z:z[1]['index']):
        a=np.asarray(fields[k],dtype='<f8')
        assert len(blob)==spec['index']*8 and list(a.shape)==spec['shape'] and np.isfinite(a).all()
        blob.extend(a.tobytes())
    assert len(blob)==59016
    return bytes(blob)

def batch(net,cal,model,te,raw,w):
    tr=flow(net,blocks(raw))
    u,r=sfit.design0(model,raw[:1],w[0])
    x=np.r_[w[0]+u[0],w[0]]
    init,par=en.init(cal,raw[0,:2]-w[0],w[0],D)
    d=en.run(tr,w[1:],(x.copy(),init[1].copy()),par)
    op=en.run(tr,w[1:],(x.copy(),init[1].copy()),en.settings(cal,'open_linear'))
    v=en.products(tr[0],d)[:,0,1:3]
    s=d[:,4:8].copy()
    s[:,0]+=v.sum(1)*r[0]
    F=design(toarrays(te['electric']),cal,raw,w[1:],tr,op[:,4],s[:,0])
    value=s.copy()
    value[:,0]+=F@te['weights']['TE']
    return x,np.column_stack((d[:,:4],value,d[:,4:8],s[:,0])),r[0]


def fit(net,ids,order):
    """Fit on complete training records. order is used only for TE/S training and cross-fitting."""
    assert sorted(ids)==sorted(order) and set(ids)<=set(IDS)
    mom={i:en.moments(net,data(i)) for i in ids}
    cal=en.fit([data(i) for i in ids],[mom[i] for i in ids])
    te,rows=calibrate_te(net,mom,order)
    records={i:sfit.make(net,i) for i in order}
    model=sfit.solve(sfit.tape(records,order,cal))
    assert np.array_equal(model['S']['coef'][:,1:],model['anchor'][:,1:])
    return cal,model,te,rows

def write(destination,net,dyn,cal,model,te,rows):
    destination.mkdir(parents=True,exist_ok=False)
    p=destination/'full_TH11.bin'
    p.write_bytes(pack(net,cal,model,te))
    save(destination/'model.json',dict(name='SP-NODE',abi='TES-v4-1',key='full_TH11.bin',weights=p.name,
                                        sha=sha(p),dynamics=dyn,train=ORDER))
    save(destination/'te.json',dict(TH=dyn,**te))
    save(destination/'s.json',dict(train=ORDER,TH=dyn,model=model,windows=len(rows)))
    state,par=en.init(cal,np.zeros(2),20.,D)
    save(destination/'D.json',dict(P0=state[1],Q=par[0],R=par[2],initial='leave-one-profile-out residuals'))
    outcsv(destination/'inner_windows.csv',rows)

def full(destination,weights=WEIGHTS):
    verify_source()
    net=thermal(weights)
    assert not any(p.requires_grad for p in net.parameters())
    ck=torch.load(weights,map_location='cpu',weights_only=True)
    assert ck['train']==SOURCE['checkpoint_order'] and ck['intervals']==95498
    for k,v in thermal().state_dict().items():
        assert torch.equal(net.state_dict()[k],v),k
    cal,model,te,rows=fit(net,ORDER,ORDER)
    write(destination,net,sha(weights),cal,model,te,rows)
    result=SPNode(destination)
    ref=SPNode()
    assert result.parameter_sha==ref.parameter_sha
    print('Recalibrated',len(ORDER),'records, TE weights',te['weights']['TE'],'S loss',model['S']['objective'])
    print('Identical SP-NODE pack',result.parameter_sha)
    return net,cal,model,te
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('--weights',type=Path,default=WEIGHTS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    full(args.destination,args.weights)
