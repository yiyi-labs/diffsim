"""Single reproducible CLI for import, math checks, train, evaluate, export."""
import sys,argparse,subprocess,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from thermotwin.data import prepare, locate_source
p=argparse.ArgumentParser();p.add_argument('action',choices=['import','math','train','evaluate','pipeline','export']);p.add_argument('--csv',default=None);p.add_argument('--model',default='all');p.add_argument('--seed',type=int);p.add_argument('--resume',action='store_true');a=p.parse_args()
if a.action=='import':print(prepare(locate_source(a.csv)))
elif a.action=='pipeline':subprocess.run([sys.executable,str(root/'scripts/inverse_pipeline.py')],check=True)
elif a.action=='math':subprocess.run([sys.executable,str(root/'scripts/numerical_report.py')],check=True)
elif a.action=='train':
    import yaml
    from thermotwin.training import train
    cfg=yaml.safe_load((root/'configs/training.yaml').read_text())
    for model in cfg['models'] if a.model=='all' else [a.model]:
        for seed in cfg['seeds'] if a.seed is None else [a.seed]:train(model,seed,cfg,a.resume)
elif a.action=='evaluate':
    from thermotwin.evaluation import evaluate
    evaluate()
else:
    target=root/'artifacts/thermotwin_results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for folder in ['docs','configs','data/manifests','artifacts/training','artifacts/figures','artifacts/screenshots','artifacts/inverse']:
            for f in (root/folder).rglob('*'):
                if f.is_file():z.write(f,f.relative_to(root))
        for f in (root/'artifacts').glob('*.json'):z.write(f,f.relative_to(root))
        for f in (root/'artifacts').glob('*.xml'):z.write(f,f.relative_to(root))
        for f in (root/'artifacts/experiments').rglob('*.json'):
            if 'checkpoints' not in f.parts:z.write(f,f.relative_to(root))
    print(target)
