"""Kaggle measures_v2.csv -> data/processed/profile_<id>.npz (native 2 Hz inputs and temperatures per profile)
and the fixed train / validation / test split in data/manifests/splits.json.

    .venv\\Scripts\\python.exe scripts/prepare_data.py [path\\to\\measures_v2.csv]

Without a path it reads data/raw/measures_v2.csv.  Dataset (CC BY-SA 4.0):
https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.data import RAW, STATES, VAL_IDS, TEST_IDS

SOURCE = 'https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature'


def prepare(csv, root=ROOT):
    frame = pd.read_csv(csv)
    cols = RAW + STATES + ['profile_id']
    assert set(cols) <= set(frame), 'missing columns'
    assert np.isfinite(frame[cols].to_numpy()).all(), 'missing or non-finite values'
    groups = {int(k): g for k, g in frame.groupby('profile_id', sort=False)}
    ids = np.array(sorted(groups)); np.random.default_rng(30).shuffle(ids)     # whole profiles, seed 30
    n = len(ids); m = max(1, round(n * .15))                                     # 15 % validation, 15 % test
    split = {'train': ids[:n - 2 * m].tolist(), 'validation': ids[n - 2 * m:n - m].tolist(), 'test': ids[n - m:].tolist()}
    assert sorted(split['validation']) == sorted(VAL_IDS) and sorted(split['test']) == sorted(TEST_IDS)

    out = root / 'data/processed'; out.mkdir(parents=True, exist_ok=True)
    for k, g in groups.items():
        np.savez(out / f'profile_{k}.npz', u=g[RAW].to_numpy(np.float32), y=g[STATES].to_numpy(np.float32))

    man = root / 'data/manifests'; man.mkdir(parents=True, exist_ok=True)
    path = man / 'data_manifest.json'
    meta = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    meta.update(source=SOURCE, sha256=hashlib.sha256(Path(csv).read_bytes()).hexdigest(), rows=len(frame),
                columns=frame.columns.tolist(), profile_lengths={str(k): len(g) for k, g in groups.items()})
    for name, obj in (('splits', split), ('data_manifest', meta)):
        (man / f'{name}.json').write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    return meta


if __name__ == '__main__':
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data/raw/measures_v2.csv'
    meta = prepare(csv)
    print(f"{meta['rows']:,} rows, {len(meta['profile_lengths'])} profiles -> data/processed")
