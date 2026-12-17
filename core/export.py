"""Engineering analysis on the physical network and the results export (artifacts/inverse/pipeline.json).

Steady state, critical current and the safe envelope need the voltage-derived
features at operating points that never occurred in the data, so V^2 and the
field-weakening current are replaced by small non-negative proxies fitted on
the training set.  The analysis then uses exactly the same A(u), b(u) as the
dynamic model.
"""
import json
import numpy as np
import torch
from scipy.optimize import nnls
from .data import F, FEATURES, ROOT


# ------------------------------------------------------------ operating-point proxies
def fit_proxies(train):
    """V2 ~ c1 w^2 + c2 I2 w^2 + c3 I2 ;  i_d-/100 ~ e1 w^2 + e2 |I|/100 * w  (non-negative LS)."""
    U = np.vstack([p['u'] for p in train])
    I2, w, w2 = U[:, F['I2']], U[:, F['w']], U[:, F['w2']]
    Xv = np.column_stack([w2, I2 * w2, I2]); cv, _ = nnls(Xv, U[:, F['V2']])
    idn = np.divide(U[:, F['idn_w']], w, out=np.zeros_like(w), where=w > 0.05)
    keep = w > 0.05
    Xd = np.column_stack([w2, np.sqrt(I2) * w])[keep]; cd, _ = nnls(Xd, idn[keep])
    r2 = lambda X, c, y: float(1 - ((X @ c - y) ** 2).mean() / y.var())
    return {'V2': cv.tolist(), 'idn': cd.tolist(), 'r2_V2': r2(Xv, cv, U[:, F['V2']]), 'r2_idn': r2(Xd, cd, idn[keep])}


def operating_point(T_a, T_c, I_amp, rpm, proxy):
    """Feature vector of a steady operating point (|I| in A, speed in rpm)."""
    I2, w = (I_amp / 100) ** 2, abs(rpm) / 1e3
    w2 = w ** 2
    c, e = proxy['V2'], proxy['idn']
    V2 = c[0] * w2 + c[1] * I2 * w2 + c[2] * I2
    idn = e[0] * w2 + e[1] * np.sqrt(I2) * w
    x = dict(Ta=T_a, Tc=T_c, I2=I2, w=w, w2=w2, V2=V2, I2_w=I2 * w, I2_w2=I2 * w2, V2_hyst=V2 / (w + .5), idn_w=idn * w)
    return torch.tensor([[x[n] for n in FEATURES]], dtype=torch.float64)


def steady_state(model, u, alpha=None):
    with torch.no_grad():
        A, b, _ = model.system(u, alpha=alpha) if alpha is not None else model.system(u)
    A, b = A[0].numpy(), b[0].numpy()
    lam = float(np.linalg.eigvals(A).real.max())
    return (np.linalg.solve(A, -b) if lam < 0 else np.full(4, np.nan)), lam


# ------------------------------------------------------------ critical current (closed form)
def critical_current(model, rpm, alpha=None):
    """A = -C^{-1}K + alpha a_cu I2 e_w e_w^T.  By the matrix determinant lemma the first
    eigenvalue crosses zero at  I2_c = 1 / (alpha a_cu [K^{-1}]_ww),  K = K(w) symmetric."""
    with torch.no_grad():
        p = model.params()
        a = float(model.alpha()) if alpha is None else alpha
        u = operating_point(25., 25., 0., rpm, {'V2': [0, 0, 0], 'idn': [0, 0]})
        A0, _, C = model.system(u, alpha=0.0)
        K = (-A0[0] * C[:, None]).numpy()
    return float(100 / np.sqrt(a * float(p['a_cu']) * np.linalg.inv(K)[3, 3]))


def envelope(model, T_c, proxy, alpha=None, limit_w=120., limit_pm=100., hi=600.):
    out = []
    for n in np.linspace(0, 6000, 25):
        lo, top = 0., hi
        for _ in range(40):
            mid = .5 * (lo + top)
            T, lam = steady_state(model, operating_point(25., T_c, mid, n, proxy), alpha)
            ok = lam < 0 and T[3] <= limit_w and T[0] <= limit_pm
            lo, top = (mid, top) if ok else (lo, mid)
        T, _ = steady_state(model, operating_point(25., T_c, lo, n, proxy), alpha)
        out.append({'rpm': float(n), 'i_max_a': float(lo), 'T_pm_c': float(T[0]), 'T_w_c': float(T[3]),
                    'binding': 'winding' if abs(T[3] - limit_w) < abs(T[0] - limit_pm) else 'magnet'})
    return out


# ------------------------------------------------------------ JSON
def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj); return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, np.ndarray): return clean(obj.tolist())
    if isinstance(obj, torch.Tensor): return clean(obj.tolist())
    return obj


def write_pipeline(result, path=ROOT / 'artifacts/inverse/pipeline.json'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(result), ensure_ascii=False), encoding='utf-8')
    return path
