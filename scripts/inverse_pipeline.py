"""Run the data-to-ODE inverse pipeline and freeze artifacts/inverse/pipeline.json.

    .venv\Scripts\python.exe scripts/inverse_pipeline.py [--max-nfev 100]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import json
from thermotwin import ROOT
sys.stdout.reconfigure(encoding='utf-8')
from thermotwin.data import dump
from thermotwin.inverse import run, audit, SPECS

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-nfev', type=int, default=100)
    parser.add_argument('--refit', action='store_true', help='ignore artifacts/inverse/fits.json')
    parser.add_argument('--audit-only', action='store_true', help='recompute audit block of an existing run')
    args = parser.parse_args()
    if args.audit_only:
        path = ROOT / 'artifacts/inverse/pipeline.json'; r = json.loads(path.read_text(encoding='utf-8'))
        r['audit'] = audit(r['inverse']['theta'], SPECS[r['inverse']['chosen']]); dump(path, r)
        sys.exit()
    run(max_nfev=args.max_nfev, log=lambda m: print(m, flush=True), refit=args.refit)
