"""Data-to-ODE inverse pipeline: Kaggle observations -> smoothing -> parameter
estimation -> forward simulation -> residual diagnostics.

Everything here is FP64 and independent of the neural checkpoints, so the
physics gray-box and the sparse (SINDy) model are reproducible from the raw
profiles alone.  Notation (used verbatim on the report page):

    state      T = [T_pm, T_y, T_t, T_w]           (degC)
    inputs     u = [T_a, T_c, u_d, u_q, n, i_d, i_q]
    derived    I2 = (i_d^2 + i_q^2) / (100 A)^2,   w = n / 1000 rpm
    model      C dT/dt = -K(w) T + G_b T_bnd + p(u, T_w)
               p_w = a_cu I2 [1 + alpha_cu (T_w - 20)]   (copper feedback)

C_w is fixed to 1 (only capacity ratios are identifiable from temperature
data); every other parameter is estimated in log space so positivity holds.
"""
from __future__ import annotations

import time
import numpy as np
import torch
from scipy.optimize import least_squares, lsq_linear
from scipy.signal import savgol_filter
from scipy import stats

from . import ROOT, DT, INPUTS, STATES
from .data import load_profile, metadata, dump

F64 = torch.float64

DECIMATE = 10                     # 0.5 s -> 5 s; fastest identified mode >> 5 s
H = DT * DECIMATE
ALPHA_CU = 0.00393                # 1/K, annealed copper at 20 degC (IEC 60028)
SG_WINDOW, SG_ORDER = 61, 2       # 30 s Savitzky-Golay window at 2 Hz
NODE = ['pm', 'stator_yoke', 'stator_tooth', 'stator_winding']

# ---------------------------------------------------------------- data layer

FIELD_MAP = [
    # Kaggle column, symbol, role, unit, physical meaning
    ('pm', 'T_{pm}', 'state', 'degC', 'permanent magnet (rotor) surface temperature, telemetry'),
    ('stator_yoke', 'T_y', 'state', 'degC', 'stator yoke, closest to the water jacket'),
    ('stator_tooth', 'T_t', 'state', 'degC', 'stator tooth, between winding and yoke'),
    ('stator_winding', 'T_w', 'state', 'degC', 'stator winding (copper), thermocouple'),
    ('coolant', 'T_c', 'boundary', 'degC', 'coolant outflow temperature (Dirichlet boundary)'),
    ('ambient', 'T_a', 'boundary', 'degC', 'ambient temperature near the stator'),
    ('i_d,i_q', 'I^2', 'heat source', 'A^2', 'copper loss  P_cu = R(T_w) (i_d^2+i_q^2)'),
    ('motor_speed', '\\omega', 'heat source / conductance', 'rpm', 'iron loss (Steinmetz) and air-gap convection'),
    ('u_d,u_q', '|u|^2', 'diagnostic', 'V^2', 'not used by the gray-box; candidate term for SINDy'),
    ('profile_id', 'k', 'grouping', '-', 'independent measurement session; split and CV unit'),
    ('torque', '-', 'excluded', 'Nm', 'not measurable in the field; excluded to prevent leakage'),
]


def decimate(u, y, factor=DECIMATE):
    """Anti-aliased decimation: inputs are block means (zero-order hold of the
    interval average), temperatures are taken at block boundaries."""
    n = (len(u) - 1) // factor
    ub = u[:n * factor].reshape(n, factor, -1).mean(1)
    i2 = ((u[:n * factor, 5] ** 2 + u[:n * factor, 6] ** 2) / 1e4).reshape(n, factor).mean(1)
    w = (np.abs(u[:n * factor, 4]) / 1e3).reshape(n, factor).mean(1)
    w2 = ((u[:n * factor, 4] / 1e3) ** 2).reshape(n, factor).mean(1)
    v2 = ((u[:n * factor, 2] ** 2 + u[:n * factor, 3] ** 2) / 1e4).reshape(n, factor).mean(1)
    feats = np.column_stack([ub[:, 0], ub[:, 1], i2, w, w2, v2, ub[:, 5] / 100, ub[:, 6] / 100])
    return feats, y[:n * factor + 1:factor]
# feats columns: 0 T_a, 1 T_c, 2 I2, 3 w, 4 w^2, 5 V2, 6 i_d/100, 7 i_q/100


def smooth(y, window=SG_WINDOW, order=SG_ORDER):
    """Savitzky-Golay value and derivative (degC, degC/s) at 2 Hz."""
    window = min(window, len(y) - (1 - len(y) % 2))
    value = savgol_filter(y, window, order, axis=0, mode='interp')
    slope = savgol_filter(y, window, order, deriv=1, delta=DT, axis=0, mode='interp')
    return value, slope


def load_split(name):
    out = []
    for pid in metadata('splits')[name]:
        u, y = load_profile(pid)
        f, yb = decimate(u.astype(np.float64), y.astype(np.float64))
        out.append({'pid': int(pid), 'u': f, 'y': yb, 'split': name})
    return out


# ------------------------------------------------------- physics gray-box

PARAMS = [
    # name, latex, unit, init, group
    ('C_pm', 'C_{pm}/C_w', '-', 3.0, 'capacity'),
    ('C_y', 'C_y/C_w', '-', 3.0, 'capacity'),
    ('C_t', 'C_t/C_w', '-', 1.0, 'capacity'),
    ('g_pt', 'g_{pt}', '1/s', 2e-3, 'conductance'),
    ('kappa', '\\kappa_{air}', '1/krpm', 0.2, 'conductance'),
    ('g_pw', 'g_{pw}', '1/s', 5e-4, 'conductance'),
    ('g_ty', 'g_{ty}', '1/s', 1e-2, 'conductance'),
    ('g_tw', 'g_{tw}', '1/s', 5e-3, 'conductance'),
    ('g_yw', 'g_{yw}', '1/s', 1e-3, 'conductance'),
    ('g_yc', 'g_{yc}', '1/s', 1e-2, 'boundary'),
    ('g_tc', 'g_{tc}', '1/s', 1e-3, 'boundary'),
    ('g_wc', 'g_{wc}', '1/s', 1e-3, 'boundary'),
    ('g_pc', 'g_{pc}', '1/s', 5e-4, 'boundary'),
    ('g_pa', 'g_{pa}', '1/s', 2e-4, 'boundary'),
    ('a_cu', 'a_{cu}', 'K/s', 5e-3, 'loss'),
    ('a_y1', 'a_{y,1}', 'K/s', 2e-3, 'loss'),
    ('a_y2', 'a_{y,2}', 'K/s', 1e-3, 'loss'),
    ('a_t1', 'a_{t,1}', 'K/s', 2e-3, 'loss'),
    ('a_t2', 'a_{t,2}', 'K/s', 1e-3, 'loss'),
    ('a_p2', 'a_{pm,2}', 'K/s', 1e-3, 'loss'),
    ('a_pi', 'a_{pm,I}', 'K/s', 1e-3, 'loss'),
    ('alpha', '\alpha_{cu}', '1/K', ALPHA_CU, 'feedback'),
    ('a_y3', 'a_{y,3}', 'K/s', 1e-4, 'loss'),
    ('a_t3', 'a_{t,3}', 'K/s', 1e-4, 'loss'),
]
P = {name: k for k, (name, *_ ) in enumerate(PARAMS)}
THETA0 = np.log([p[3] for p in PARAMS])
LOWER = -16.0                      # log lower bound: exp(-16) ~ 1e-7, i.e. path switched off
PRUNE_TOL = 0.05                   # within 5 % of the bound value counts as pruned (boundary estimate)
BASE = [k for k, p in enumerate(PARAMS) if p[0] not in ('alpha', 'a_y3', 'a_t3')]

# Nested hypotheses, each warm-started from its parent; selected on validation.
SPECS = {
    'M0': {'feedback': False, 'flux': False, 'label': '常系数损耗热网络'},
    'M1': {'feedback': True, 'flux': False, 'label': '+ 铜阻温度反馈（α 待估）'},
    'M2': {'feedback': True, 'flux': True, 'label': '+ 磁通相关铁损 |u|²'},
}
M2 = SPECS['M2']


def active(spec):
    return BASE + ([P['alpha']] if spec['feedback'] else []) + ([P['a_y3'], P['a_t3']] if spec['flux'] else [])


def system(theta, u, spec=M2):
    """theta (full log-parameter vector, torch), u (N,8) -> A (N,4,4), b (N,4).
    Terms switched off by `spec` are exactly zero (nested hypotheses)."""
    e = torch.exp(theta)
    alpha = e[P['alpha']] if spec['feedback'] else torch.zeros((), dtype=e.dtype)
    flux = 1.0 if spec['flux'] else 0.0
    N = u.shape[0]
    C = torch.stack([e[P['C_pm']], e[P['C_y']], e[P['C_t']], torch.ones((), dtype=e.dtype)])
    w, I2 = u[:, 3], u[:, 2]
    g_pt = e[P['g_pt']] * (1 + e[P['kappa']] * w)      # speed-assisted air-gap convection
    K = torch.zeros(N, 4, 4, dtype=e.dtype)
    edges = [(0, 2, g_pt), (0, 3, e[P['g_pw']].expand(N)), (2, 1, e[P['g_ty']].expand(N)),
             (2, 3, e[P['g_tw']].expand(N)), (1, 3, e[P['g_yw']].expand(N))]
    for i, j, g in edges:
        K[:, i, i] += g; K[:, j, j] += g; K[:, i, j] -= g; K[:, j, i] -= g
    gc = torch.stack([e[P['g_pc']], e[P['g_yc']], e[P['g_tc']], e[P['g_wc']]])
    ga = torch.stack([e[P['g_pa']], torch.zeros((), dtype=e.dtype), torch.zeros((), dtype=e.dtype), torch.zeros((), dtype=e.dtype)])
    K = K + torch.diag_embed((gc + ga).expand(N, 4))
    cu = e[P['a_cu']] * I2
    p = torch.stack([e[P['a_p2']] * u[:, 4] + e[P['a_pi']] * I2 * w,
                     e[P['a_y1']] * w + e[P['a_y2']] * u[:, 4] + flux * e[P['a_y3']] * u[:, 5],
                     e[P['a_t1']] * w + e[P['a_t2']] * u[:, 4] + flux * e[P['a_t3']] * u[:, 5],
                     cu * (1 - 20 * alpha)], -1)
    b = (p + gc * u[:, 1:2] + ga * u[:, 0:1]) / C
    A = -K / C[:, None]
    A = A.clone(); A[:, 3, 3] = A[:, 3, 3] + alpha * cu       # electrothermal feedback dR/dT
    return A, b, C


def transitions(A, b, h=H):
    N = A.shape[0]
    M = torch.zeros(N, 5, 5, dtype=A.dtype)
    M[:, :4, :4] = A; M[:, :4, 4] = b
    E = torch.linalg.matrix_exp(h * M)
    return E[:, :4, :4], E[:, :4, 4]


def scan(Phi, q, x0):
    """x_{k+1} = Phi_k x_k + q_k, all k; returns (N+1,4) including x0.
    Associative (Blelloch-style) prefix in log2(N) batched passes."""
    f, g = Phi.unsqueeze(0), q.unsqueeze(0)
    off = 1
    while off < f.shape[1]:
        fn = f[:, off:] @ f[:, :-off]
        gn = (f[:, off:] @ g[:, :-off].unsqueeze(-1)).squeeze(-1) + g[:, off:]
        f = torch.cat((f[:, :off], fn), 1); g = torch.cat((g[:, :off], gn), 1)
        off *= 2
    x = (f[0] @ x0).reshape(-1, 4) + g[0]
    return torch.cat((x0[None], x), 0)


def simulate(theta, prof, spec=M2, x0=None):
    u = torch.as_tensor(prof['u'])
    A, b, _ = system(theta, u, spec)
    Phi, q = transitions(A, b)
    x0 = torch.as_tensor(prof['y'][0] if x0 is None else x0)
    return scan(Phi, q, x0)


def residuals(theta, profiles, spec=M2):
    return torch.cat([(simulate(theta, p, spec) - torch.as_tensor(p['y']))[1:].reshape(-1) for p in profiles])


def expand(x, spec, base):
    full = np.array(base, dtype=np.float64); full[active(spec)] = x
    return full


def jacobian(theta, profiles, spec=M2, h=1e-5):
    """Central-difference Jacobian w.r.t. the ACTIVE log-parameters (truncation
    O(h^2), round-off ~eps/h ~ 1e-11).  Checked against forward-mode AD by
    verify_jacobian(); 2k residual sweeps are ~8x cheaper than vmap(jvp)
    through batched matrix_exp on CPU."""
    x = np.asarray(theta, dtype=np.float64); cols = []
    with torch.no_grad():
        for k in active(spec):
            d = np.zeros_like(x); d[k] = h
            cols.append(((residuals(torch.tensor(x + d), profiles, spec) -
                          residuals(torch.tensor(x - d), profiles, spec)) / (2 * h)).numpy())
    return np.column_stack(cols)


def verify_jacobian(theta, profile, spec=M2):
    ad = torch.func.jacfwd(lambda t: residuals(t, [profile], spec))(torch.tensor(theta)).numpy()[:, active(spec)]
    fd = jacobian(theta, [profile], spec)
    return float(np.max(np.abs(ad - fd)) / max(np.max(np.abs(ad)), 1e-12))


def fit_graybox(profiles, spec=M2, theta0=THETA0, max_nfev=60, log=print):
    """Simulation-error (output-error) nonlinear least squares, trust-region
    reflective with Jacobian scaling.  Each residual evaluation integrates all
    training profiles open loop from their measured T(0)."""
    history = []; idx = active(spec)
    def fun(x):
        with torch.no_grad():
            r = residuals(torch.tensor(expand(x, spec, theta0)), profiles, spec).numpy()
        history.append(float(np.sqrt(np.mean(r ** 2))))
        return r
    t0 = time.perf_counter()
    x0 = np.asarray(theta0)[idx]
    res = least_squares(fun, x0, jac=lambda x: jacobian(expand(x, spec, theta0), profiles, spec), method='trf',
                        x_scale='jac', max_nfev=max_nfev, bounds=(np.full(len(x0), LOWER), np.full(len(x0), 4.)), verbose=0)
    theta = expand(res.x, spec, theta0)
    log(f'gray-box {spec["label"]}: rmse {np.sqrt(np.mean(res.fun ** 2)):.3f} status {res.status} nfev {res.nfev} {time.perf_counter()-t0:.1f}s')
    return res, theta, history


def covariance(theta, profiles, spec=M2, index=None):
    """Naive Gauss-Newton and profile-clustered sandwich covariance (log space).
    Residuals inside one profile are strongly autocorrelated, so the profile
    (an independent measurement session) is the unit of independence."""
    th = torch.tensor(theta)
    J = jacobian(theta, profiles, spec)
    if index is not None: J = J[:, index]          # interior parameters only (regular inference)
    with torch.no_grad(): rs = [residuals(th, [p], spec).numpy() for p in profiles]
    sizes = np.cumsum([0] + [len(r) for r in rs])
    Js = [J[a:b] for a, b in zip(sizes[:-1], sizes[1:])]
    r = np.concatenate(rs)
    n, k = J.shape
    JtJ = J.T @ J
    bread = np.linalg.pinv(JtJ)
    sigma2 = float(r @ r / (n - k))
    meat = sum(np.outer(Jg.T @ rg, Jg.T @ rg) for Jg, rg in zip(Js, rs))
    G = len(profiles)
    robust = bread @ meat @ bread * G / (G - 1)
    F = JtJ / sigma2                 # Fisher information, iid-Gaussian idealisation
    eig, vec = np.linalg.eigh(F)
    return {'naive': sigma2 * bread, 'robust': robust, 'sigma': np.sqrt(sigma2),
            'fisher_eig': eig, 'fisher_vec': vec, 'n': n}


# ---------------------------------------------------------------- SINDy

def library(u, T):
    """Candidate terms for dT_i/dt.  Every term is affine in T so the
    identified model can be integrated with the same exact ZOH scheme.
    Returns names, and for each node i: Theta_i (N,K) evaluated, plus the
    affine pieces (A_row (N,K,4), b (N,K)) to rebuild A(u), b(u)."""
    N = len(u)
    pieces = {}
    for i in range(4):
        terms = []
        e = np.eye(4)
        for j in range(4):
            if j != i:
                terms.append((f'T_{{{NODE_TEX[j]}}}-T_{{{NODE_TEX[i]}}}', np.tile(e[j] - e[i], (N, 1)), np.zeros(N)))
        terms.append((f'T_c-T_{{{NODE_TEX[i]}}}', np.tile(-e[i], (N, 1)), u[:, 1]))
        terms.append((f'T_a-T_{{{NODE_TEX[i]}}}', np.tile(-e[i], (N, 1)), u[:, 0]))
        terms.append(('I^2', np.zeros((N, 4)), u[:, 2]))
        terms.append((f'I^2 T_{{{NODE_TEX[i]}}}', u[:, 2:3] * e[i], np.zeros(N)))
        terms.append(('\\omega', np.zeros((N, 4)), u[:, 3]))
        terms.append(('\\omega^2', np.zeros((N, 4)), u[:, 4]))
        terms.append(('I^2\\omega', np.zeros((N, 4)), u[:, 2] * u[:, 3]))
        terms.append((f'\\omega(T_{{t}}-T_{{{NODE_TEX[i]}}})' if i != 2 else '\\omega(T_y-T_t)',
                      u[:, 3:4] * ((e[2] - e[i]) if i != 2 else (e[1] - e[2])), np.zeros(N)))
        terms.append(('|u|^2', np.zeros((N, 4)), u[:, 5]))
        terms.append(('i_d', np.zeros((N, 4)), u[:, 6]))
        terms.append(('1', np.zeros((N, 4)), np.ones(N)))
        pieces[i] = terms
    return pieces

NODE_TEX = ['pm', 'y', 't', 'w']


def theta_matrix(terms, T):
    return np.column_stack([(Ar * T).sum(1) + b for _, Ar, b in terms])


# Terms whose coefficient is a conductance or a loss gain must be >= 0 for the
# identified model to be a passive heat network (second law + loss >= 0).
SIGNED = {'1', 'i_d', '|u|^2'}            # free-sign distractor terms
FREE_SIGN_PREFIX = r'\omega('             # speed-modulated convection correction


def sign_bounds(names):
    lo = np.array([-np.inf if (n in SIGNED or n.startswith(FREE_SIGN_PREFIX) or n.startswith('I^2 T')) else 0.
                   for n in names])
    return lo, np.full(len(names), np.inf)


def stlsq(X, y, lam, ridge=1e-6, iters=20, bounds=None):
    """Sequentially thresholded least squares (Brunton et al. 2016) on
    column-normalised features; with bounds it becomes a sequence of
    bound-constrained ridge problems (physics-constrained SINDy)."""
    scale = np.linalg.norm(X, axis=0) / np.sqrt(len(X)); scale[scale == 0] = 1
    Z = X / scale; ystd = y.std()
    aug = np.sqrt(ridge * len(Z))
    def solve(mask):
        Zb = Z[:, mask]
        if bounds is None:
            return np.linalg.solve(Zb.T @ Zb + ridge * len(Z) * np.eye(mask.sum()), Zb.T @ y)
        A = np.vstack([Zb, aug * np.eye(mask.sum())]); rhs = np.r_[y, np.zeros(mask.sum())]
        return lsq_linear(A, rhs, bounds=(bounds[0][mask], bounds[1][mask]), method='bvls').x
    mask = np.ones(Z.shape[1], bool); xi = np.zeros(Z.shape[1])
    for _ in range(iters):
        xi = np.zeros(Z.shape[1]); xi[mask] = solve(mask)
        new = np.abs(xi) >= lam * ystd
        if (new == mask).all(): break
        mask = new
        if not mask.any(): xi[:] = 0; break
    xi[~mask] = 0
    return xi / scale


def sindy_system(coef, u):
    N = len(u)
    pieces = library(u, None)
    A = np.zeros((N, 4, 4)); b = np.zeros((N, 4))
    for i in range(4):
        for c, (_, Ar, bb) in zip(coef[i], pieces[i]):
            if c != 0:
                A[:, i, :] += c * Ar; b[:, i] += c * bb
    return A, b


def sindy_simulate(coef, prof):
    A, b = sindy_system(coef, prof['u'])
    Phi, q = transitions(torch.tensor(A), torch.tensor(b))
    return scan(Phi, q, torch.tensor(prof['y'][0])).numpy()


def sindy_data(split):
    """Equation-error regression data: SG-smoothed states and SG derivatives
    at 2 Hz, then block-sampled with the same decimation as the gray-box."""
    rows_u, rows_T, rows_d = [], [], []
    for pid in metadata('splits')[split]:
        u, y = load_profile(pid)
        u = u.astype(np.float64); y = y.astype(np.float64)
        Ts, dT = smooth(y)
        f, _ = decimate(u, y)
        n = len(f)
        mid = np.arange(n) * DECIMATE + DECIMATE // 2   # derivative at interval midpoint
        rows_u.append(f); rows_T.append(Ts[mid]); rows_d.append(dT[mid])
    return np.vstack(rows_u), np.vstack(rows_T), np.vstack(rows_d)


def fit_sindy(lams, val, log=print):
    U, T, D = sindy_data('train')
    pieces = library(U, T)
    thetas = {i: theta_matrix(pieces[i], T) for i in range(4)}
    names = {i: [n for n, *_ in pieces[i]] for i in range(4)}
    results = {}
    for variant in ['unconstrained', 'constrained']:
        sweep = []
        for lam in lams:
            coef = [stlsq(thetas[i], D[:, i], lam, bounds=sign_bounds(names[i]) if variant == 'constrained' else None)
                    for i in range(4)]
            sims = [sindy_simulate(coef, p) for p in val]
            ok = all(np.isfinite(s).all() and np.abs(s).max() < 1e3 for s in sims)
            rmse = float(np.sqrt(np.mean(np.concatenate([((s - p['y']) ** 2).ravel() for s, p in zip(sims, val)])))) if ok else None
            r2 = [float(1 - np.mean((thetas[i] @ coef[i] - D[:, i]) ** 2) / D[:, i].var()) for i in range(4)]
            lo = [sign_bounds(names[i])[0] for i in range(4)]
            violations = int(sum(((c < 0) & (l == 0)).sum() for c, l in zip(coef, lo)))
            sweep.append({'lambda': float(lam), 'terms': int(sum((c != 0).sum() for c in coef)), 'val_rmse': rmse,
                          'derivative_r2': r2, 'sign_violations': violations, 'coef': [c.tolist() for c in coef]})
            log(f'SINDy[{variant}] lambda={lam:.3g}: terms {sweep[-1]["terms"]} val rmse {rmse} violations {violations}')
        valid = [s for s in sweep if s['val_rmse'] is not None]
        floor = min(s['val_rmse'] for s in valid)
        # parsimony: sparsest model within 10 % of the best validation RMSE
        pick = min([s for s in valid if s['val_rmse'] <= 1.1 * floor], key=lambda s: (s['terms'], s['val_rmse']))
        results[variant] = {'sweep': sweep, 'pick': pick}
    return results, names


# ----------------------------------------------------- residual diagnostics

def acf(x, nlags):
    x = x - x.mean(); d = x @ x
    return np.array([1.0] + [float(x[:-k] @ x[k:] / d) for k in range(1, nlags + 1)])


def ljung_box(x, lags=20):
    n = len(x); r = acf(x, lags)[1:]
    Q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    return float(Q), float(stats.chi2.sf(Q, lags))


def diagnostics(residual, nlags=120):
    """residual: list over profiles of (N,4).  ACF averaged across profiles."""
    out = []
    for j in range(4):
        series = [r[:, j] for r in residual if len(r) > nlags + 5]
        a = np.mean([acf(s, nlags) for s in series], 0)
        lb = [ljung_box(s) for s in series]
        pooled = np.concatenate([r[:, j] for r in residual])
        q = np.linspace(0.01, 0.99, 41)
        out.append({'acf': a.tolist(), 'ljung_box_q_median': float(np.median([v[0] for v in lb])),
                    'ljung_box_p_max': float(max(v[1] for v in lb)),
                    'qq_theoretical': stats.norm.ppf(q).tolist(),
                    'qq_sample': ((np.quantile(pooled, q) - pooled.mean()) / pooled.std()).tolist(),
                    'skew': float(stats.skew(pooled)), 'kurtosis_excess': float(stats.kurtosis(pooled)),
                    'mean': float(pooled.mean()), 'std': float(pooled.std())})
    return out


def metrics(pred, true):
    e = pred - true
    return {'rmse': np.sqrt((e ** 2).mean(0)).tolist(), 'mae': np.abs(e).mean(0).tolist(),
            'max': np.abs(e).max(0).tolist(), 'bias': e.mean(0).tolist()}


def horizon_curve(errors, edges_s):
    """Pooled RMSE of open-loop error as a function of time since t0."""
    out = []
    for lo, hi in zip(edges_s[:-1], edges_s[1:]):
        rows = [e[int(lo / H):int(hi / H)] for e in errors if len(e) > int(lo / H)]
        rows = [r for r in rows if len(r)]
        out.append(np.sqrt(np.mean(np.vstack(rows) ** 2, 0)).tolist() if rows else None)
    return out


# --------------------------------------------- operating-envelope analysis

def steady_state(theta, T_a, T_c, I_amp, rpm, spec=M2):
    u = torch.tensor([[T_a, T_c, I_amp ** 2 / 1e4, rpm / 1e3, (rpm / 1e3) ** 2, 0., 0., 0.]], dtype=F64)
    A, b, _ = system(torch.tensor(theta), u, spec)
    A = A[0].numpy(); b = b[0].numpy()
    lam = np.linalg.eigvals(A).real.max()
    T = np.linalg.solve(A, -b) if lam < 0 else np.full(4, np.nan)
    return T, float(lam)


def critical_current(theta, rpm=3000., spec=M2):
    """Thermal-runaway threshold: smallest I with lambda_max(A(I)) = 0.
    A is similar to a symmetric matrix minus a rank-one positive diagonal
    perturbation, so the crossing is real and monotone in I (bisection)."""
    lo, hi = 0., 1e5
    if steady_state(theta, 25, 25, hi, rpm, spec)[1] < 0: return float('inf')
    for _ in range(80):
        mid = .5 * (lo + hi)
        if steady_state(theta, 25, 25, mid, rpm, spec)[1] < 0: lo = mid
        else: hi = mid
    return .5 * (lo + hi)


def envelope(theta, T_c, limit_w=120., limit_pm=100., spec=M2):
    """Max continuous current per speed such that steady T_w<=limit_w and
    T_pm<=limit_pm (magnet demagnetisation margin)."""
    speeds = np.linspace(0, 6000, 25); out = []
    for n in speeds:
        lo, hi = 0., 600.
        for _ in range(40):
            mid = .5 * (lo + hi); T, lam = steady_state(theta, 25., T_c, mid, n, spec)
            ok = lam < 0 and T[3] <= limit_w and T[0] <= limit_pm
            lo, hi = (mid, hi) if ok else (lo, mid)
        T, _ = steady_state(theta, 25., T_c, lo, n, spec)
        out.append({'rpm': float(n), 'i_max_a': float(lo), 'binding': 'winding' if abs(T[3] - limit_w) < abs(T[0] - limit_pm) else 'magnet'})
    return out


# ----------------------------------------------------------- numerical audit

def audit(theta, spec, log=print):
    """Independent checks of the numerics behind the published numbers."""
    from scipy.integrate import solve_ivp
    th = torch.tensor(theta)
    train = load_split('train')
    pid = metadata('splits')['test'][0]
    u, y = load_profile(pid); u = u.astype(np.float64); y = y.astype(np.float64)
    out = {'jacobian_fd_vs_ad_rel': verify_jacobian(theta, train[0], spec)}
    # (a) decimation: 5 s block-mean ZOH vs native 0.5 s ZOH, same parameters
    n = 2400                                                     # first 20 min
    f1, _ = decimate(u[:n + 1], y[:n + 1], 1)
    with torch.no_grad():
        A1, b1, _ = system(th, torch.tensor(f1), spec)
        Phi, q = transitions(A1, b1, DT)
        fine = scan(Phi, q, torch.tensor(y[0])).numpy()[::DECIMATE]
        coarse = simulate(th, {'u': decimate(u[:n + 1], y[:n + 1])[0], 'y': y[:n + 1:DECIMATE]}, spec).numpy()
    out['decimation_max_c'] = float(np.max(np.abs(fine[:len(coarse)] - coarse)))
    # (b) exact ZOH step vs adaptive DOP853 on the same piecewise-constant input
    A1n, b1n = A1.numpy(), b1.numpy()
    rhs = lambda t, x: A1n[min(int(t / DT), n - 1)] @ x + b1n[min(int(t / DT), n - 1)]
    ref = solve_ivp(rhs, (0, n * DT), y[0], method='DOP853', rtol=1e-10, atol=1e-10,
                    t_eval=np.arange(0, n + 1, DECIMATE) * DT, max_step=DT)
    out['zoh_vs_dop853_max_c'] = float(np.max(np.abs(ref.y.T - fine[:ref.y.shape[1]])))
    # (c) contraction over every training input: lambda_max of the symmetrised A
    worst = -np.inf
    for p in train:
        with torch.no_grad(): A, _, C = system(th, torch.tensor(p['u']), spec)
        s = torch.sqrt(C)
        Asym = (s[:, None] * A / s[None, :]).numpy()          # C^1/2 A C^-1/2, symmetric
        worst = max(worst, float(np.linalg.eigvalsh(.5 * (Asym + np.swapaxes(Asym, 1, 2))).max()))
    out['max_lambda_symmetrised_per_s'] = worst
    out['symmetry_defect'] = float(np.max(np.abs(Asym - np.swapaxes(Asym, 1, 2))))
    log(f'audit {out}')
    return out


# ----------------------------------------------------------------- driver


def certificates(theta, spec, sindy_coef, profiles, log=print):
    """Incremental-stability certificates of the three final ODE models on
    every operating point of every profile (train + validation + test).

    gray-box / neural ODE: A = -C^{-1}K with K = L + G_b symmetric positive
      definite, so V = 1/2 e^T C e decays at rate lambda_max(C^{1/2} A C^{-1/2}) < 0.
    SINDy: off-diagonals are non-negative conductances (Metzler), so the
      infinity-norm log-norm mu_inf(A) = max_i (a_ii + sum_j |a_ij|) < 0 proves
      contraction for the time-varying system.
    """
    from .training import load_checkpoint
    import json as _json
    release = _json.loads((ROOT / 'artifacts/release.json').read_text())
    model = load_checkpoint(release['model'], release['seed'])[0]
    out = {'graybox': [], 'sindy': [], 'neural_ode': []}
    for prof in profiles:
        with torch.no_grad():
            A, _, C = system(torch.tensor(theta), torch.tensor(prof['u']), spec)
            r = torch.sqrt(C)
            S = r[..., :, None] * A / r[..., None, :]
            gb = torch.linalg.eigvalsh(0.5 * (S + S.transpose(-1, -2)))[..., -1].max().item()
        As, _ = sindy_system(sindy_coef, prof['u'])
        dg = np.einsum('nii->ni', As)
        mu = (dg + np.abs(As).sum(-1) - np.abs(dg)).max()
        u_raw, _ = load_profile(prof['pid'])
        with torch.no_grad():
            Cn = model.coefficients(torch.tensor(u_raw[::DECIMATE]).float())[0].double()
            An, _ = model.matrices(torch.tensor(u_raw[::DECIMATE]).float())
            rn = torch.sqrt(Cn)
            Sn = rn[:, None] * An.double() / rn[None, :]
            nn_ = torch.linalg.eigvalsh(0.5 * (Sn + Sn.transpose(-1, -2)))[..., -1].max().item()
        for k, v in [('graybox', gb), ('sindy', float(mu)), ('neural_ode', nn_)]:
            out[k].append({'pid': prof['pid'], 'split': prof.get('split'), 'rate_per_s': v})
    summary = {}
    for k, rows in out.items():
        worst = max(r['rate_per_s'] for r in rows)
        summary[k] = {'worst_rate_per_s': worst, 'slowest_tau_min': -1 / worst / 60 if worst < 0 else None,
                      'profiles': len(rows), 'stable_profiles': sum(r['rate_per_s'] < 0 for r in rows),
                      'per_profile': rows,
                      'criterion': {'graybox': 'lambda_max(sym C^1/2 A C^-1/2)', 'sindy': 'mu_inf(A)',
                                    'neural_ode': 'lambda_max(sym C^1/2 A C^-1/2)'}[k]}
        log(f'certificate {k}: worst rate {worst:.3e} 1/s, stable {summary[k]["stable_profiles"]}/{len(rows)}')
    return summary


def clean(obj):
    """Strict JSON: non-finite floats (e.g. I_c = inf when no feedback) -> null."""
    if isinstance(obj, dict): return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)): return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer): return int(obj)
    return obj


def run(max_nfev=60, log=print, out='artifacts/inverse/pipeline.json', refit=False):
    torch.set_num_threads(8)
    t_start = time.perf_counter()
    train, val, test = load_split('train'), load_split('validation'), load_split('test')
    split = metadata('splits'); manifest = metadata('data_manifest')

    # 1) data card + preprocessing evidence on a showcase test profile
    show = split['test'][0]
    u, y = load_profile(show); u = u.astype(np.float64); y = y.astype(np.float64)
    Ts, dT = smooth(y)
    fd = np.gradient(y, DT, axis=0)
    noise = (y - Ts).std(0)
    window = slice(0, min(len(y), 2400))       # first 20 min at full rate
    ix = np.arange(window.start, window.stop, 2)
    preprocessing = {
        'profile_id': int(show), 'time_s': (ix * DT).tolist(),
        'raw': y[ix].tolist(), 'smoothed': Ts[ix].tolist(),
        'derivative_fd': fd[ix].tolist(), 'derivative_sg': dT[ix].tolist(),
        'noise_std_c': noise.tolist(),
        'derivative_noise_ratio': (np.std(fd - dT, 0) / np.maximum(np.std(dT, 0), 1e-9)).tolist(),
        'sg': {'window': SG_WINDOW, 'order': SG_ORDER, 'window_s': SG_WINDOW * DT},
        'decimation': {'factor': DECIMATE, 'h_s': H},
    }

    # 2) inverse problem: nested hypotheses M0 < M1 < M2, warm-started, selected on validation only
    cache = ROOT / 'artifacts/inverse/fits.json'
    import json
    cached = json.loads(cache.read_text()) if cache.exists() and not refit else {}
    if cached.get('data_sha256') != manifest['sha256'] or cached.get('max_nfev') != max_nfev: cached = {}
    fits = {}; theta = THETA0.copy()
    for key, spec in SPECS.items():
        if key in cached.get('fits', {}):
            c = cached['fits'][key]; theta = np.array(c['theta']); hist = c['history']; nfev, status = c['nfev'], c['status']
            log(f'gray-box {key}: reused cached fit')
        else:
            res, theta, hist = fit_graybox(train, spec, theta0=theta, max_nfev=max_nfev, log=log)
            nfev, status = int(res.nfev), int(res.status)
        with torch.no_grad():
            tr = residuals(torch.tensor(theta), train, spec).numpy()
            vr = residuals(torch.tensor(theta), val, spec).numpy()
        n = len(vr); idx_k = active(spec)
        pruned = [PARAMS[k][0] for k in idx_k if theta[k] <= LOWER + PRUNE_TOL]
        k_eff = len(idx_k) - len(pruned)
        fits[key] = {'theta': theta.copy(), 'history': hist, 'spec': spec, 'k': len(idx_k), 'k_eff': k_eff,
                     'pruned': pruned, 'nfev': nfev, 'status': status,
                     'val_rmse': float(np.sqrt(np.mean(vr ** 2))), 'train_rmse': float(np.sqrt(np.mean(tr ** 2))),
                     'alpha_hat': float(np.exp(theta[P['alpha']])) if spec['feedback'] else None,
                     'alpha_at_bound': bool(spec['feedback'] and theta[P["alpha"]] <= LOWER + PRUNE_TOL),
                     'aic': float(n * np.log(np.mean(vr ** 2)) + 2 * k_eff),
                     'bic': float(n * np.log(np.mean(vr ** 2)) + k_eff * np.log(n))}
    dump(cache, {'data_sha256': manifest['sha256'], 'max_nfev': max_nfev,
                 'fits': {k: {'theta': v['theta'].tolist(), 'history': v['history'], 'nfev': v['nfev'], 'status': v['status']} for k, v in fits.items()}})
    # parsimony: the smallest model whose validation RMSE is within 1 % of the best
    floor = min(v['val_rmse'] for v in fits.values())
    chosen = min([k for k, v in fits.items() if v['val_rmse'] <= 1.01 * floor], key=lambda k: (fits[k]['k_eff'], fits[k]['k']))
    best = fits[chosen]; theta = best['theta']; spec = best['spec']
    idx_all = active(spec)
    interior = [j for j, k in enumerate(idx_all) if theta[k] > LOWER + PRUNE_TOL]
    idx = [idx_all[j] for j in interior]
    cov = covariance(theta, train, spec, interior)
    sd = np.sqrt(np.diag(cov['robust'])); sd_naive = np.sqrt(np.diag(cov['naive']))
    corr = cov['robust'] / np.outer(sd, sd)
    params = [{'name': PARAMS[k][0], 'tex': PARAMS[k][1], 'unit': PARAMS[k][2], 'group': PARAMS[k][4],
               'value': float(np.exp(theta[k])),
               'ci_low': float(np.exp(theta[k] - 1.96 * s_)), 'ci_high': float(np.exp(theta[k] + 1.96 * s_)),
               'rel_se_robust': float(s_), 'rel_se_naive': float(sn)}
              for k, s_, sn in zip(idx, sd, sd_naive)]
    pruned = [{'name': PARAMS[k][0], 'tex': PARAMS[k][1], 'group': PARAMS[k][4]} for k in idx_all if k not in idx]
    weakest = cov['fisher_vec'][:, 0]
    identifiability = {'fisher_eigenvalues': cov['fisher_eig'].tolist(),
                       'condition_number': float(cov['fisher_eig'][-1] / max(cov['fisher_eig'][0], 1e-300)),
                       'weakest_direction': [{'name': PARAMS[idx[k]][0], 'tex': PARAMS[idx[k]][1], 'weight': float(weakest[k])}
                                             for k in np.argsort(-np.abs(weakest))[:5]],
                       'correlation': corr.tolist(), 'names': [PARAMS[k][1] for k in idx]}

    # 3) SINDy on smoothed derivatives; threshold chosen on validation open-loop RMSE
    lams = [0.0, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]
    sindy, names = fit_sindy(lams, val, log=log)
    sindy_coef = [np.array(c) for c in sindy['constrained']['pick']['coef']]
    sindy_free = [np.array(c) for c in sindy['unconstrained']['pick']['coef']]

    # 4) forward simulation on test profiles + neural ODE comparison
    release = __import__('json').loads((ROOT / 'artifacts/release.json').read_text())
    neural_tag = f"{release['model']}_{release['seed']}"
    per_profile, curves = [], {}
    errs = {'graybox': [], 'sindy': [], 'sindy_free': [], 'neural_ode': [], 'lptn_nn': []}
    for prof in test:
        pid = prof['pid']
        with torch.no_grad():
            gb = simulate(torch.tensor(theta), prof, spec).numpy()
        sp = sindy_simulate(sindy_coef, prof)
        sf = sindy_simulate(sindy_free, prof)
        nn = np.load(ROOT / f'artifacts/predictions/{neural_tag}_{pid}.npz')['prediction'][::DECIMATE][:len(gb)]
        lp = np.load(ROOT / f'artifacts/predictions/lptn_33_{pid}.npz')['prediction'][::DECIMATE][:len(gb)]
        truth = prof['y']
        row = {'pid': pid, 'duration_min': (len(truth) - 1) * H / 60}
        for key, pred in [('graybox', gb), ('sindy', sp), ('sindy_free', sf), ('neural_ode', nn), ('lptn_nn', lp)]:
            row[key] = metrics(pred, truth); errs[key].append(pred - truth)
        per_profile.append(row)
        step = max(1, len(truth) // 500)
        curves[str(pid)] = {'time_s': (np.arange(0, len(truth), step) * H).tolist(),
                            'truth': truth[::step].tolist(), 'graybox': gb[::step].tolist(),
                            'sindy': sp[::step].tolist(), 'neural_ode': nn[::step].tolist(),
                            'current_a': np.sqrt(prof['u'][::step, 2] * 1e4).tolist(),
                            'speed_rpm': (prof['u'][::step, 3] * 1e3).tolist(),
                            'coolant_c': prof['u'][::step, 1].tolist()}

    summary = {}
    for key, e in errs.items():
        E = np.vstack(e)
        summary[key] = {'rmse': np.sqrt((E ** 2).mean(0)).tolist(), 'mae': np.abs(E).mean(0).tolist(),
                        'rmse_all': float(np.sqrt((E ** 2).mean())), 'mae_all': float(np.abs(E).mean()),
                        'p95_all': float(np.quantile(np.abs(E), .95))}
    edges = [0, 600, 1200, 1800, 2700, 3600, 5400, 7200, 10800, 14400]
    horizon = {k: horizon_curve(errs[k], edges) for k in ['graybox', 'sindy', 'neural_ode']}
    diag = {k: diagnostics(errs[k]) for k in ['graybox', 'sindy', 'neural_ode']}

    # residual vs load (heteroscedasticity / structural misfit)
    I_all = np.concatenate([np.sqrt(p['u'][:, 2] * 1e4) for p in test])
    load_bins = np.quantile(I_all, np.linspace(0, 1, 9))
    by_load = {}
    for k in ['graybox', 'neural_ode']:
        E = np.vstack([e[1:] for e in errs[k]])
        rows = []
        for lo, hi in zip(load_bins[:-1], load_bins[1:]):
            m = (I_all >= lo) & (I_all <= hi)
            rows.append({'i_mid': float(.5 * (lo + hi)), 'mean': E[m].mean(0).tolist(), 'std': E[m].std(0).tolist()})
        by_load[k] = rows

    # 5) sensitivity (tangent-linear) on the showcase profile, active parameters only
    prof = next(p for p in test if p['pid'] == show)
    S = torch.func.jacfwd(lambda t: simulate(t, prof, spec))(torch.tensor(theta)).numpy()[:, :, idx]   # interior params
    sens_rms = np.sqrt((S ** 2).mean(0)).T                     # (k,4) degC per unit log change
    order = np.argsort(-sens_rms.max(1))
    step = max(1, len(S) // 400)
    sensitivity = {'profile_id': int(show), 'rms': sens_rms.tolist(), 'names': [PARAMS[k][0] for k in idx],
                   'order': order.tolist(), 'time_s': (np.arange(0, len(S), step) * H).tolist(),
                   'top_traces': {PARAMS[idx[k]][0]: S[::step, :, k].tolist() for k in order[:4]}}

    # 6) stability, critical threshold and operating envelope
    th = torch.tensor(theta)
    spec_fb = {**spec, 'feedback': True}; spec_lin = {**spec, 'feedback': False}
    theta_phys = theta.copy(); theta_phys[P['alpha']] = np.log(ALPHA_CU)   # copper constant as physical prior
    spectrum = []
    for n in np.linspace(0, 6000, 13):
        u1 = torch.tensor([[25, 40, 1.0, n / 1e3, (n / 1e3) ** 2, 0, 0, 0]], dtype=F64)
        A, _, C = system(th, u1, spec)
        ev = np.sort(np.linalg.eigvals(A[0].numpy()).real)
        spectrum.append({'rpm': float(n), 'tau_s': (-1 / ev).tolist()})
    Ic = critical_current(theta_phys, 3000., spec_fb)
    Ic_rpm = [{'rpm': float(n), 'i_c_a': critical_current(theta_phys, float(n), spec_fb)} for n in np.linspace(0, 6000, 13)]
    I_grid = np.linspace(0, min(Ic * .97, 900.), 60)
    bif = []
    for I in I_grid:
        T1, l1 = steady_state(theta_phys, 25, 40, I, 3000., spec_fb)
        T0, _ = steady_state(theta_phys, 25, 40, I, 3000., spec_lin)
        bif.append({'i_a': float(I), 'T_feedback': T1.tolist(), 'T_linear': T0.tolist(), 'lambda_max': l1})
    env = {str(tc): envelope(theta_phys, tc, spec=spec_fb) for tc in [25, 45, 65]}
    env_lin = envelope(theta_phys, 25, spec=spec_lin)

    result = {
        'meta': {'source': manifest['source'], 'sha256': manifest['sha256'], 'rows': manifest['rows'],
                 'profiles': len(manifest['profile_lengths']), 'splits': {k: len(v) for k, v in split.items()},
                 'dt_raw_s': DT, 'h_s': H, 'alpha_cu_handbook': ALPHA_CU, 'runtime_s': None,
                 'neural_model': neural_tag, 'field_map': [dict(zip(['column', 'symbol', 'role', 'unit', 'meaning'], r)) for r in FIELD_MAP],
                 'inputs': INPUTS, 'states': STATES},
        'preprocessing': preprocessing,
        'inverse': {'chosen': chosen, 'selection': 'smallest effective model within 1% of best validation RMSE',
                    'models': {k: {kk: v[kk] for kk in ['val_rmse', 'train_rmse', 'aic', 'bic', 'alpha_hat', 'alpha_at_bound', 'k', 'k_eff', 'pruned', 'history', 'nfev', 'status']} | {'label': v['spec']['label']} for k, v in fits.items()},
                    'pruned': pruned, 'lower_bound': float(np.exp(LOWER)),
                    'params': params, 'identifiability': identifiability, 'sigma_c': cov['sigma'], 'n_residuals': cov['n'],
                    'theta': theta.tolist()},
        'sindy': {v: {'sweep': [{k: x for k, x in r.items() if k != 'coef'} for r in sindy[v]['sweep']],
                      'lambda': sindy[v]['pick']['lambda'], 'coef': sindy[v]['pick']['coef'],
                      'terms': sindy[v]['pick']['terms'], 'sign_violations': sindy[v]['pick']['sign_violations'],
                      'derivative_r2': sindy[v]['pick']['derivative_r2']} for v in sindy} | {'names': names},
        'forecast': {'summary': summary, 'per_profile': per_profile, 'curves': curves,
                     'horizon_edges_s': edges, 'horizon_rmse': horizon},
        'diagnostics': {'acf_lag_s': H, 'by_method': diag, 'by_load': by_load},
        'sensitivity': sensitivity,
        'stability': {'spectrum': spectrum, 'critical_current_a': Ic, 'critical_current_by_rpm': Ic_rpm, 'bifurcation': bif,
                      'feedback_alpha': ALPHA_CU, 'feedback_source': 'handbook copper coefficient (IEC 60028) on fitted network', 'envelope_linear_25': env_lin,
                      'max_current_in_data_a': float(np.sqrt(((np.vstack([p['u'] for p in train + val + test])[:, 2]) * 1e4).max())),
                      'envelope': env, 'limits': {'winding_c': 120., 'pm_c': 100.}},
    }
    result['audit'] = audit(theta, spec, log)
    result['stability']['certificates'] = certificates(theta, spec, sindy_coef, train + val + test, log)
    result['meta']['runtime_s'] = time.perf_counter() - t_start
    dump(ROOT / out, clean(result))
    log(f'pipeline done in {result["meta"]["runtime_s"]:.0f}s')
    return result
