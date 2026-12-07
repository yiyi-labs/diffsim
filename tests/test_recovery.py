import numpy as np
import pytest
import torch
from thermotwin import training
from thermotwin.models import ThermalModel


@pytest.mark.parametrize('variant',[False,True])
def test_interrupted_training_resumes_same_parameters(tmp_path,monkeypatch,variant):
    norm={'mean':[0.]*10,'std':[100.]*10,'target_std':[10.]*4}
    cfg=dict(threads=1,learning_rate=.001,epochs=4,window=4,steps_per_epoch=1,batch_size=2,gradient_clip=1.,validation_every=1,patience=20)
    if variant: cfg.update(width=16,loss='huber',experiment_id='recovery')
    relative='artifacts/experiments/recovery/checkpoints' if variant else 'artifacts/checkpoints'
    u=np.tile(np.array([20,25,30,40,1000,0,30.],dtype=np.float32),(30,1));y=np.tile(np.arange(4,dtype=np.float32)+30,(30,1))
    monkeypatch.setattr(training,'metadata',lambda key:{'splits':{'train':[1],'validation':[2],'test':[3]},'normalization':norm,'data_manifest':{'sha256':'synthetic-test'}}[key])
    monkeypatch.setattr(training,'load_profile',lambda _: (u,y))
    monkeypatch.setattr(training,'create_model',lambda _,config=None: ThermalModel(norm=norm,width=(config or {}).get('width',32)))
    monkeypatch.setattr(training,'validate',lambda *_: 5.)  # Forces nonzero early-stop history.
    monkeypatch.setattr(training,'ROOT',tmp_path/'continuous')
    training.train('structured',11,cfg)
    expected=torch.load(tmp_path/'continuous'/relative/'structured_11_latest.pt',weights_only=False)
    monkeypatch.setattr(training,'ROOT',tmp_path/'resumed')
    original_batch=training.batch; calls=0
    def interrupt(*a):
        nonlocal calls
        calls+=1
        if calls==4: raise RuntimeError('simulated interruption')
        return original_batch(*a)
    monkeypatch.setattr(training,'batch',interrupt)
    with pytest.raises(RuntimeError,match='simulated interruption'):training.train('structured',11,cfg)
    monkeypatch.setattr(training,'batch',original_batch)
    training.train('structured',11,cfg,resume=True)
    actual=torch.load(tmp_path/'resumed'/relative/'structured_11_latest.pt',weights_only=False)
    for k in expected['state_dict']:torch.testing.assert_close(actual['state_dict'][k],expected['state_dict'][k],rtol=0,atol=0)
    assert actual['stale']==expected['stale']==3
    assert [v['loss'] for v in actual['history']]==[v['loss'] for v in expected['history']]
