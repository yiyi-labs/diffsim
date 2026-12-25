"""Virtual magnet sensor: start from a quasi-steady estimate of the unmeasured nodes, then
correct the model's prediction with the measured temperatures (discrete Kalman filter).

Works with any of the three models: it only uses the exact ZOH matrices of
dT/dt = A(u) T + b(u), so no model is retrained.
"""
import torch
from .data import H
from .ode import zoh

SENSORS = {'winding': [3], 'stator': [1, 2, 3]}         # measured nodes (pm = 0 is never measured)


def quasi_steady(model, batch, measured):
    """T(0) at power-up: measured nodes from the data, the others (always the magnet)
    solved from dT_U/dt = 0 at t = 0, i.e. A_UU T_U = -(b_U + A_UM T_M)."""
    with torch.no_grad():
        A, b, _ = model.system(batch['u'][:, :1])
    A, b = A[:, 0], b[:, 0]; T0 = batch['y'][:, 0].clone()
    U = [i for i in range(4) if i not in measured]
    rhs = -(b[:, U] + (A[:, U][:, :, measured] * T0[:, None, measured]).sum(-1))
    T0[:, U] = torch.linalg.solve(A[:, U][:, :, U], rhs)               # A_UU is invertible for a symmetric network
    return T0


def kalman(model, batch, x0, sensors, q, r, p0=(100., 1., 1., 1.), h=H):
    """Filtered states (B,T+1,4).  Process noise q*I per 5 s step, measurement noise r*I
    (q, r scalars or one value per profile); P0 = diag(p0).  Updates use the measured
    nodes in `sensors`; padded steps are skipped."""
    with torch.no_grad():
        A, b, _ = model.system(batch['u'])
        m = batch['mask'][..., None]
        Phi, qk = zoh(A * m[..., None], b * m, h)
        B, T = Phi.shape[:2]
        Hm = torch.eye(4, dtype=Phi.dtype)[sensors]                        # (m,4)
        q = torch.as_tensor(q, dtype=Phi.dtype).reshape(-1, 1, 1); r = torch.as_tensor(r, dtype=Phi.dtype).reshape(-1, 1, 1)
        I4, Q, R = torch.eye(4, dtype=Phi.dtype), q * torch.eye(4, dtype=Phi.dtype), r * torch.eye(len(sensors), dtype=Phi.dtype)
        x, P = x0.clone(), torch.diag(torch.tensor(p0, dtype=Phi.dtype)).expand(B, 4, 4).clone()
        out = [x]
        for k in range(T):
            x = (Phi[:, k] @ x[..., None])[..., 0] + qk[:, k]
            P = Phi[:, k] @ P @ Phi[:, k].transpose(-1, -2) + Q
            S = Hm @ P @ Hm.T + R
            K = P @ Hm.T @ torch.linalg.inv(S)                               # (B,4,m)
            innov = batch['y'][:, k + 1, sensors] - x[:, sensors]
            on = batch['mask'][:, k]
            x = torch.where(on[:, None], x + (K @ innov[..., None])[..., 0], x)
            IKH = I4 - K @ Hm
            P = torch.where(on[:, None, None], IKH @ P @ IKH.transpose(-1, -2) + K @ R @ K.transpose(-1, -2), P)
            out.append(x)
    return torch.stack(out, 1)


def pm_rmse(pred, batch, k0=0, k1=None):
    """Magnet RMSE over real steps k0 <= k < k1 (k counts 5 s steps after t = 0), pooled over profiles."""
    e = (pred[:, 1:, 0] - batch['y'][:, 1:, 0])[:, k0:k1]
    m = batch['mask'][:, k0:k1]
    return float(torch.sqrt((e[m] ** 2).mean()))


def tune(model, batch, x0, sensors, grid_q, grid_r):
    """(q, r) with the lowest magnet RMSE on `batch`; every grid point runs in one batched pass."""
    G, B = len(grid_q) * len(grid_r), len(batch['pid'])
    qs = torch.tensor([q for q in grid_q for _ in grid_r]).repeat_interleave(B)
    rs = torch.tensor([r for _ in grid_q for r in grid_r]).repeat_interleave(B)
    big = {'u': batch['u'].repeat(G, 1, 1), 'y': batch['y'].repeat(G, 1, 1), 'mask': batch['mask'].repeat(G, 1)}
    pred = kalman(model, big, x0.repeat(G, 1), sensors, qs, rs)
    e = ((pred[:, 1:, 0] - big['y'][:, 1:, 0]) ** 2 * big['mask']).reshape(G, B, -1).sum((1, 2))
    rmse = torch.sqrt(e / batch['mask'].sum())
    g = int(torch.argmin(rmse))
    return float(qs[g * B]), float(rs[g * B]), float(rmse[g])
