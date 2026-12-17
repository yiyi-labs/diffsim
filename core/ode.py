"""Shared solver for every model:  dT/dt = A(u) T + b(u)  on the 5 s grid.

Exact zero-order hold through the 5x5 augmented matrix exponential, then an
associative prefix scan, so a whole batch of variable-length profiles is one
differentiable call.  Metrics and stability certificates are defined here once
so the three models are scored identically.
"""
import numpy as np
import torch
from .data import H



def pack(profiles):
    """Pad variable-length profiles: u (B,T,F), y (B,T+1,4), mask (B,T) True on real steps."""
    B, T = len(profiles), max(len(p['u']) for p in profiles)
    u = torch.zeros(B, T, profiles[0]['u'].shape[1], dtype=torch.float64)
    y = torch.zeros(B, T + 1, 4, dtype=torch.float64)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for i, p in enumerate(profiles):
        n = len(p['u'])
        u[i, :n] = torch.as_tensor(p['u']); y[i, :n + 1] = torch.as_tensor(p['y']); mask[i, :n] = True
    return {'u': u, 'y': y, 'mask': mask, 'pid': [p['pid'] for p in profiles], 'n': [len(p['u']) for p in profiles]}


def zoh(A, b, h=H):
    """exp(h [[A, b], [0, 0]]) = [[Phi, q], [0, 1]]:  T_{k+1} = Phi_k T_k + q_k exactly."""
    M = torch.zeros(*A.shape[:-2], 5, 5, dtype=A.dtype)
    M[..., :4, :4] = A
    M[..., :4, 4] = b
    E = torch.linalg.matrix_exp(h * M)
    return E[..., :4, :4], E[..., :4, 4]


def scan(Phi, q, x0):
    """All states of x_{k+1} = Phi_k x_k + q_k in log2(T) batched passes; returns (B,T+1,4)."""
    f, g = Phi, q
    off = 1
    while off < f.shape[1]:
        fn = f[:, off:] @ f[:, :-off]
        gn = (f[:, off:] @ g[:, :-off].unsqueeze(-1)).squeeze(-1) + g[:, off:]
        f = torch.cat((f[:, :off], fn), 1); g = torch.cat((g[:, :off], gn), 1)
        off *= 2
    x = (f @ x0[:, None, :, None]).squeeze(-1) + g
    return torch.cat((x0[:, None], x), 1)


def simulate(model, batch, x0=None, h=H):
    """Open-loop trajectory of `model` (anything with .system(u) -> A, b, C) from x0 (default: measured T(0))."""
    A, b, _ = model.system(batch['u'])
    m = batch['mask'][..., None]
    A = A * m[..., None]; b = b * m                    # padding steps: exp(0) = I, no drift
    Phi, q = zoh(A, b, h)
    return scan(Phi, q, batch['y'][:, 0] if x0 is None else x0)


def masked_mse(pred, batch):
    """Point-weighted MSE over real steps, four nodes weighted equally."""
    m = batch['mask'][..., None]
    e = (pred[:, 1:] - batch['y'][:, 1:]) * m
    return (e ** 2).sum() / (m.sum() * 4)


def errors(pred, batch):
    """List of (n,4) numpy error arrays, one per profile (initial point excluded)."""
    e = (pred - batch['y']).detach().numpy()
    return [e[i, 1:n + 1] for i, n in enumerate(batch['n'])]


def metrics(errs):
    E = np.vstack(errs)
    return {'rmse': np.sqrt((E ** 2).mean(0)).tolist(), 'mae': np.abs(E).mean(0).tolist(),
            'rmse_all': float(np.sqrt((E ** 2).mean())), 'mae_all': float(np.abs(E).mean()),
            'p95_all': float(np.quantile(np.abs(E), .95))}


def evaluate(model, batch, x0=None):
    with torch.no_grad():
        pred = simulate(model, batch, x0)
    errs = errors(pred, batch)
    return metrics(errs), pred, errs


def contraction_rates(model, batch, criterion='energy', weights=None):
    """Slowest contraction rate per profile over all of its operating points.
    energy:  lambda_max(sym C^1/2 A C^-1/2)  (V = 1/2 e^T C e, Lyapunov)
    mu_inf:  max_i (a_ii + sum_{j!=i} |a_ij| d_j / d_i)  (log-norm of D^-1 A D in the
             infinity norm, V = max_i |e_i| / d_i; d = 1 gives the plain mu_inf)
    Both bound the decay of the difference of two trajectories, also for time-varying A(u(t))."""
    with torch.no_grad():
        A, _, C = model.system(batch['u'])
        if criterion == 'energy':
            r = torch.sqrt(C)
            S = r[..., :, None] * A / r[..., None, :]
            rate = torch.linalg.eigvalsh(0.5 * (S + S.transpose(-1, -2)))[..., -1]
        else:
            if weights is not None:
                w = torch.as_tensor(np.asarray(weights, dtype=np.float64))
                A = A * w[None, :] / w[:, None]
            d = torch.diagonal(A, dim1=-2, dim2=-1)
            rate = (d + A.abs().sum(-1) - d.abs()).max(-1).values
    rate = rate.masked_fill(~batch['mask'], -np.inf)
    return rate.max(1).values.numpy()


def mu_inf_weights(model, batches, floor=0.05):
    """Common weights d > 0 for the weighted infinity-norm certificate.
    For a Metzler A the weighted row condition is (A d)_i < 0; a linear programme
    maximises the margin s in  A_k d <= -s  over every step k of the batches."""
    from scipy.optimize import linprog
    with torch.no_grad():
        rows = np.concatenate([model.system(b['u'])[0][b['mask']].numpy().reshape(-1, 4) for b in batches.values()])
    rows = np.unique(np.round(rows, 12), axis=0)
    res = linprog(c=[0, 0, 0, 0, -1], A_ub=np.hstack([rows, np.ones((len(rows), 1))]), b_ub=np.zeros(len(rows)),
                  A_eq=[[1, 1, 1, 1, 0]], b_eq=[4], bounds=[(floor, None)] * 4 + [(None, None)], method='highs')
    return (res.x[:4] / res.x[3]).tolist()


def certificate(model, batches, criterion='energy', weights=None):
    rows = []
    for split, batch in batches.items():
        for pid, r in zip(batch['pid'], contraction_rates(model, batch, criterion, weights)):
            rows.append({'pid': int(pid), 'split': split, 'rate_per_s': float(r)})
    worst = max(r['rate_per_s'] for r in rows)
    name = {'energy': 'lambda_max(sym C^1/2 A C^-1/2)', 'mu_inf': 'mu_inf(A)' if weights is None else 'mu_inf(D^-1 A D)'}[criterion]
    out = {'worst_rate_per_s': worst, 'slowest_tau_min': -1 / worst / 60 if worst < 0 else None,
           'profiles': len(rows), 'stable_profiles': int(sum(r['rate_per_s'] < 0 for r in rows)),
           'per_profile': rows, 'criterion': name}
    if weights is not None: out['weights'] = list(weights)
    return out
