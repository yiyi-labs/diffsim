"""Require all refitted deterministic controls to match the preserved fold models."""
from .dataset import *
def check(path):
    verify_source()
    for f in SPLITS:
        for m in ('LPTN','SINDy'):
            def weights(root):return torch.load(root/f/(m+'.pt'),weights_only=True,map_location='cpu')
            a=weights(path);b=weights(ARCHIVE)
            assert a['train']==b['train'] and sorted(a['train'])==sorted(SPLITS[f]['train'])
            assert a['cfg']==b['cfg'] and set(a['state'])==set(b['state'])
            for key,t in a['state'].items():
                torch.testing.assert_close(t,b['state'][key],rtol=1e-10,atol=1e-12)
            print(f,m,len(a['train']),'refitted weights match')
if __name__=='__main__':
    check(Path(sys.argv[1]))
