"""Data layer: Kaggle profiles -> 0.5 s physical features -> 5 s block means.

Every non-linear feature (I^2, I^2*w, V^2/(w+0.5), ...) is formed point by
point at the native 0.5 s resolution and only then averaged over the 10-sample
block, so block means are energy-consistent.  Temperatures are taken at the
block boundaries, which is what the zero-order-hold step maps between.
"""
from pathlib import Path
import json
import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
DT, FACTOR = 0.5, 10                 # raw sampling 2 Hz, 10 samples per block
H = DT * FACTOR                      # model step 5 s
STATES = ['pm', 'stator_yoke', 'stator_tooth', 'stator_winding']
NODES = ['T_pm', 'T_y', 'T_t', 'T_w']
RAW = ['ambient', 'coolant', 'u_d', 'u_q', 'motor_speed', 'i_d', 'i_q']   # column order in data/processed
FEATURES = ['Ta', 'Tc', 'I2', 'w', 'w2', 'V2', 'I2_w', 'I2_w2', 'V2_hyst', 'idn_w']
F = {n: k for k, n in enumerate(FEATURES)}
VAL_IDS = [36, 20, 75, 26, 24, 45, 54, 73, 58, 55]
TEST_IDS = [21, 19, 18, 7, 47, 3, 76, 4, 31, 46]
SG_WINDOW, SG_ORDER = 61, 2          # 30 s Savitzky-Golay window at 2 Hz


def manifest(name):
    return json.loads((ROOT / f'data/manifests/{name}.json').read_text(encoding='utf-8'))


def split_ids():
    s = manifest('splits')
    assert sorted(s['validation']) == sorted(VAL_IDS) and sorted(s['test']) == sorted(TEST_IDS)
    return {'train': [int(p) for p in s['train']], 'val': VAL_IDS, 'test': TEST_IDS}


def load_raw(pid):
    """Native 2 Hz record of one profile: inputs (N,7) in RAW order, states (N,4)."""
    z = np.load(ROOT / f'data/processed/profile_{pid}.npz')
    return z['u'].astype(np.float64), z['y'].astype(np.float64)


def features(raw):
    """(N,7) raw columns -> (N,10) physical features, point by point."""
    Ta, Tc, ud, uq, n, i_d, i_q = raw.T
    I2 = (i_d ** 2 + i_q ** 2) / 1e4             # (100 A)^2
    w = np.abs(n) / 1e3                          # krpm
    w2 = (n / 1e3) ** 2
    V2 = (ud ** 2 + uq ** 2) / 1e4               # (100 V)^2
    return np.column_stack([Ta, Tc, I2, w, w2, V2, I2 * w, I2 * w2, V2 / (w + 0.5),
                            np.maximum(-i_d, 0) / 100 * w])


def block(raw, y, factor=FACTOR):
    """Block means of the features and block-boundary temperatures: u (n,10), y (n+1,4)."""
    n = (len(raw) - 1) // factor
    u = features(raw)[:n * factor].reshape(n, factor, -1).mean(1)
    return u, y[:n * factor + 1:factor]


def smooth(y):
    """Savitzky-Golay value and derivative (degC, degC/s) at 2 Hz."""
    return (savgol_filter(y, SG_WINDOW, SG_ORDER, axis=0, mode='interp'),
            savgol_filter(y, SG_WINDOW, SG_ORDER, deriv=1, delta=DT, axis=0, mode='interp'))


def load_datasets(splits=('train', 'val'), cache_path=ROOT / 'data/data_cache.npz'):
    """{split: [{'pid','u','y'}]} on the 5 s grid.  The test split is only
    returned when asked for explicitly (notebook 04)."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        z = np.load(cache_path)
        blocks = {int(k[2:]): (z[k], z['y_' + k[2:]]) for k in z.files if k.startswith('u_')}
    else:
        blocks = {}
        for ids in split_ids().values():
            for pid in ids:
                blocks[pid] = block(*load_raw(pid))
        np.savez_compressed(cache_path, **{f'u_{p}': u for p, (u, _) in blocks.items()},
                            **{f'y_{p}': y for p, (_, y) in blocks.items()})
    ids = split_ids()
    return {s: [{'pid': p, 'u': blocks[p][0], 'y': blocks[p][1], 'split': s} for p in ids[s]] for s in splits}
