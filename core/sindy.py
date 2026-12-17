"""Physics-constrained SINDy on the shared feature pool (written by notebooks/sindy.ipynb).

For every node i the right-hand side is a sparse combination of candidate terms
that are affine in T, so the identified model is again  dT/dt = A(u) T + b(u)
and runs on the same exact ZOH solver.  Conductance-type and loss-type terms
are constrained to be non-negative (bounded least squares), which makes A a
Metzler matrix: a passive heat network.
"""
import numpy as np
import torch
from torch import nn
from scipy.optimize import lsq_linear
from .data import F

NODE = ['pm', 'y', 't', 'w']
LOSS_TERMS = [('I^2', 'I2'), ('I^2\\omega', 'I2_w'), ('I^2\\omega^2', 'I2_w2'), ('\\omega', 'w'), ('\\omega^2', 'w2'),
              ('|u|^2', 'V2'), ('|u|^2/(\\omega+0.5)', 'V2_hyst'), ('i_{d-}\\omega', 'idn_w')]


def terms(i):
    """Candidate terms of node i: (name, kind, other, modulator, lower bound).
    kind 'diff': (T_other - T_i), 'loss': feature, 'fb': I^2 T_i (copper feedback, free sign)."""
    out = []
    others = [(f'T_{{{NODE[j]}}}', j) for j in range(4) if j != i] + [('T_c', 'Tc'), ('T_a', 'Ta')]
    for mod, mname in [(None, ''), ('w', '\\omega')]:
        for oname, j in others:
            out.append((f'{mname}({oname}-T_{{{NODE[i]}}})', 'diff', j, mod, 0.0))
    out += [(name, 'loss', f, None, 0.0) for name, f in LOSS_TERMS]  #下界0
    out.append((f'I^2 T_{{{NODE[i]}}}', 'fb', None, None, -np.inf))
    return out


def theta(u, T, i):
    """Evaluate the candidate terms of node i: u (N,10) features, T (N,4) -> (N,K)."""
    cols = []
    for _, kind, j, mod, _ in terms(i):
        if kind == 'diff':
            other = T[:, j] if isinstance(j, int) else u[:, F[j]]
            v = other - T[:, i]
            cols.append(v * u[:, F[mod]] if mod else v)
        elif kind == 'loss':
            cols.append(u[:, F[j]])
        else:
            cols.append(u[:, F['I2']] * T[:, i])
    return np.column_stack(cols)


def stlsq(X, y, lam, lower, ridge=1e-6, iters=20):
    """Sequentially thresholded bounded least squares on column-normalised features."""
    scale = np.linalg.norm(X, axis=0) / np.sqrt(len(X)); scale[scale == 0] = 1
    Z, ystd, aug = X / scale, y.std(), np.sqrt(ridge * len(X))
    mask = np.ones(Z.shape[1], bool); xi = np.zeros(Z.shape[1])
    for _ in range(iters):
        k = mask.sum()
        sol = lsq_linear(np.vstack([Z[:, mask], aug * np.eye(k)]), np.r_[y, np.zeros(k)],
                         bounds=(lower[mask], np.full(k, np.inf)), method='bvls').x
        xi = np.zeros(Z.shape[1]); xi[mask] = sol
        new = np.abs(xi) >= lam * ystd
        if (new == mask).all() or not new.any(): break
        mask = new
    xi[~mask] = 0
    return xi / scale


class SINDy(nn.Module):
    """Holds the identified coefficients; .system(u) rebuilds A(u), b(u)."""
    def __init__(self, coef):
        super().__init__()
        self.register_buffer('coef', torch.as_tensor(np.asarray(coef, dtype=np.float64)))

    def system(self, u):
        A = torch.zeros(*u.shape[:-1], 4, 4, dtype=u.dtype); b = torch.zeros(*u.shape[:-1], 4, dtype=u.dtype)
        for i in range(4):
            for c, (_, kind, j, mod, _) in zip(self.coef[i], terms(i)):
                if c == 0: continue
                if kind == 'diff':
                    s = c * (u[..., F[mod]] if mod else 1.0)
                    A[..., i, i] -= s
                    if isinstance(j, int): A[..., i, j] += s
                    else: b[..., i] += s * u[..., F[j]]
                elif kind == 'loss':
                    b[..., i] += c * u[..., F[j]]
                else:
                    A[..., i, i] += c * u[..., F['I2']]
        return A, b, None

    def n_terms(self):
        return int((self.coef != 0).sum())


def refine(coef, train, val, rounds=10, iters=20, patience=2, log=print):
    """Second stage: keep the selected terms and re-fit their coefficients on the
    open-loop trajectory error, the same objective as the LPTN.

    Each non-zero coefficient is written as sign * exp(theta), so a term that was
    non-negative stays non-negative and A stays Metzler.  L-BFGS runs in rounds of
    `iters` iterations.  A round counts only if it keeps a weighted infinity-norm
    certificate, mu_inf(D^-1 A D) < 0 at every train and validation step with common
    weights d from a linear programme; among those rounds the lowest validation RMSE is kept."""
    from .ode import simulate, masked_mse, evaluate, certificate, mu_inf_weights
    c0 = torch.as_tensor(np.asarray(coef, dtype=np.float64)); nz = c0 != 0
    sign = torch.sign(c0[nz]); theta_ = nn.Parameter(torch.log(c0[nz].abs()))
    model = SINDy(c0)

    def build():
        c = torch.zeros_like(c0); c[nz] = sign * torch.exp(theta_)
        model.coef = c
        return c

    def val_rmse():
        with torch.no_grad():
            build(); return evaluate(model, val)[0]['rmse_all']

    def certified():
        with torch.no_grad(): build()
        w = mu_inf_weights(model, {'train': train, 'val': val})
        c = certificate(model, {'train': train, 'val': val}, 'mu_inf', w)
        return c['stable_profiles'] == c['profiles'], w

    opt = torch.optim.LBFGS([theta_], lr=1, max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad(); build()
        loss = masked_mse(simulate(model, train), train)
        if not torch.isfinite(loss): loss = theta_.sum() * 0 + 1e6
        loss.backward(); return loss

    best = val_rmse(); best_theta = theta_.detach().clone(); best_w = certified()[1]; hist = [{'round': 0, 'val_rmse': best}]
    log(f'round 0: val {best:.3f}')
    wait = 0
    for r in range(1, rounds + 1):
        train_rmse = float(opt.step(closure).detach()) ** .5; v = val_rmse(); ok, w = certified()
        hist.append({'round': r, 'train_rmse': train_rmse, 'val_rmse': v, 'certified': ok})
        log(f'round {r}: train {train_rmse:.3f}  val {v:.3f}  certificate {"pass" if ok else "fail"}')
        if ok and v < best: best, best_theta, best_w, wait = v, theta_.detach().clone(), w, 0
        else:
            wait += 1
            if wait >= patience: break
    with torch.no_grad():
        theta_.copy_(best_theta); c = build()
    return c.numpy(), {'val_rmse': best, 'history': hist, 'weights': best_w}
