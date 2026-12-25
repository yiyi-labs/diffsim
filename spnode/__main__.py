from argparse import ArgumentParser
import json
from . import load
from .runtime import HERE, np

def main():
    p=ArgumentParser(description="Load SP-NODE or replay one development record")
    p.add_argument('--profile',type=int)
    args=p.parse_args()
    model=load()
    report=dict(model=model.name,records=len(model.training_profiles),parameters=model.parameter_sha,
                inputs="10x7 raw + winding at 5 s boundaries",scope="research")
    if args.profile is not None:
        if args.profile not in model.training_profiles:p.error("development records only")
        with np.load(HERE.parent/'data'/'processed'/f'profile_{args.profile}.npz') as z:
            raw=z['u'].astype(float); y=z['y'][::10].astype(float)
        out=model.predict(raw[:10*(len(y)-1)],y[:,3])
        report.update(pid=args.profile,steps=len(out),final_pm_yoke_tooth_winding=out[-1].tolist(),
           in_sample_pm_rmse=float(np.mean((out[:,0]-y[1:,0])**2)**.5))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
