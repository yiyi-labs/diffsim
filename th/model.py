"""Internal SP-NODE thermal dynamics. Seven 2 Hz signals, 5 s blocks, temperatures in deg C."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "spec.json").read_text(encoding="utf8"))
WEIGHTS = ROOT / LOCK["weights"]
DATA = ROOT.parent / "data"
BASIS = (4, 6, 3, 5, 3, 5, 2, 7)
CURRENT = (0, 1, 2, 3, 5, 8, 9)
HIST = (1, 2, 3, 5)


def features(raw):
    """(N,7) raw columns -> (N,10) physical features, point by point."""
    Ta, Tc, ud, uq, n, i_d, i_q = raw.T
    I2 = (i_d ** 2 + i_q ** 2) / 1e4             # (100 A)^2
    w = np.abs(n) / 1e3                          # krpm
    w2 = (n / 1e3) ** 2
    V2 = (ud ** 2 + uq ** 2) / 1e4               # (100 V)^2
    return np.column_stack([Ta, Tc, I2, w, w2, V2, I2 * w, I2 * w2, V2 / (w + 0.5),
                            np.maximum(-i_d, 0) / 100 * w])


def blocks(raw):
    """Ten consecutive 2 Hz samples per row of [10 physical means, H, T]."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 7 or len(raw) == 0 or len(raw) % 10:
        raise ValueError("Expected complete blocks of 10 rows in ambient, coolant, ud, uq, rpm, id, iq order")
    z = raw.reshape(-1, 10, 7)
    physical = features(raw).reshape(-1, 10, 10).mean(axis=1)
    power = (z[:, :, 2:4] * z[:, :, 5:7]).sum(axis=2) / 1e4
    slope = (z[:, -1, 1] - z[:, 0, 1]) / 4.5
    return np.column_stack((physical, power.mean(axis=1), slope))


def record(pid):
    with np.load(DATA / "processed" / f"profile_{pid}.npz") as data:
        raw, temperatures = data["u"].astype(float), data["y"].astype(float)
    stop = (len(raw) - 1) // 10 * 10
    return dict(pid=pid, u=blocks(raw[:stop]), y=temperatures[:stop + 1:10])


def zoh(A, b, h=5.0):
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


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("lo", torch.tensor([20., 180., 900.], dtype=torch.float64))
        self.register_buffer("hi", torch.tensor([180., 900., 3600.], dtype=torch.float64))
        start = torch.tensor([60., 600., 1800.], dtype=torch.float64)
        self.logits = nn.Parameter(torch.logit((start - self.lo) / (self.hi - self.lo)).repeat(4, 1))
        self.mod = nn.Linear(4, 12, bias=False)
        self.net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 4))

    def forward(self, x, state):
        q = (x + .5 * self.net(x).tanh())[..., None].expand(-1, -1, -1, 3)
        modulation = 1.5 * (self.mod(x) / 1.5).tanh().unflatten(-1, (4, 3))
        tau = self.lo + (self.hi - self.lo) * (self.logits + modulation).sigmoid()
        if state is None:
            state = q[:, 0]
        # Bound the cumulative exponent within each chunk, passing the last state on.
        out = []
        for v, rate in zip(q.split(96, 1), (-5 / tau).split(96, 1)):
            a = rate.cumsum(1).exp()
            h = a * (state[:, None] + (v * (-rate.expm1()) / a).cumsum(1))
            out.append(h)
            state = h[:, -1]
        h = torch.cat(out, 1)
        return (torch.cat([q[..., :1], h[..., :2]], -1) - h).flatten(-2), state


def head(width, count):
    return nn.Sequential(nn.Linear(48, width), nn.SiLU(), nn.Linear(width, count))


class TH(nn.Module):
    def __init__(self, mean, std, scale, em, es):
        super().__init__()
        for name, value in dict(mean=mean, std=std, scale=scale, em=em, es=es).items():
            self.register_buffer(name, value)
        self.log_capacity = nn.Parameter(torch.zeros(3))
        self.register_buffer("rms", torch.ones(12))
        inc = torch.zeros(6, 4)
        for k, (i, j) in enumerate(((0,1), (0,2), (0,3), (1,2), (1,3), (2,3))):
            inc[k, i], inc[k, j] = 1., -1.
        self.register_buffer("inc", inc)
        self.register_buffer("g_ref", torch.tensor([
            .00025, .00045, .00025, .008, .002, .01, .00015, .0003,
            .0001, .006, .0001, .0006, .0001, .0005], dtype=torch.float64))
        self.register_buffer("p_ref", torch.tensor(
            [.005, .006, .012, .012, .012, .012, .055, .015], dtype=torch.float64))
        self.history = Memory()
        self.shared = nn.Sequential(nn.Linear(19, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh())
        self.internal, self.boundary, self.loss = head(16, 6), head(16, 8), head(32, 8)
        self.side = nn.ModuleDict({"current": nn.Linear(1, 48, bias=False),
                                   "loss": nn.Linear(1, 8, bias=False)})
        self.double()

    def prepare(self, u, state=None):
        physical = u[..., :10]
        x = ((physical - self.mean) / self.std)[..., HIST]
        history, state = self.history(x, state)
        return torch.cat([physical, history / self.rms, u[..., 10:]], -1), state

    def coefficients(self, u):
        if u.ndim == 2:
            c, g, b, p = self.coefficients(u[:, None])
            return c, g[:, 0], b[:, 0], p[:, 0]
        if u.shape[-1] == 12:
            u, _ = self.prepare(u)
        current = ((u[..., :10] - self.mean) / self.std)[..., CURRENT]
        x = torch.cat([current, u[..., 10:22]], -1)
        power, slope = ((u[..., 22:] - self.em) / self.es).split(1, -1)
        z = self.shared[0](x) + self.side["current"](slope)
        z = self.shared[3](self.shared[2](self.shared[1](z)))
        g, b = self.internal(z), self.boundary(z)
        p = self.loss(z) + .4 * self.side["loss"](power.tanh()).tanh()
        g, b, p = (4 * (v / 4).tanh() for v in (g, b, p))
        cap = torch.cat([self.log_capacity.exp(), u.new_ones(1)])
        conductance = self.g_ref * torch.cat([g, b], -1).exp()
        src = self.p_ref * p.exp() * (u[..., BASIS].clamp_min(0) / self.scale)
        return (cap, conductance[..., :6], conductance[..., 6:].unflatten(-1, (4, 2)),
                src.unflatten(-1, (4, 2)).sum(-1))

    def system(self, u):
        cap, g, gb, p = self.coefficients(u)
        k = torch.einsum("...e,ei,ej->...ij", g, self.inc, self.inc) + torch.diag_embed(gb.sum(-1))
        b = (p + (gb * u[..., :2].unsqueeze(-2)).sum(-1)) / cap
        return -k / cap[:, None], b, cap

    @torch.no_grad()
    def predict(self, raw, initial, memory=None):
        """Return each block's end temperatures (N, 4) and the next memory (1, 4, 3)."""
        u = torch.from_numpy(blocks(raw))[None]
        v, memory = self.prepare(u, memory)
        A, b, _ = self.system(v)
        x = torch.as_tensor(initial, dtype=u.dtype).reshape(1, 4)
        y = scan(*zoh(A, b), x)
        return y[0, 1:].clone(), memory.clone()


def load(path=WEIGHTS):
    path = Path(path)
    if path.resolve() == WEIGHTS.resolve() and hashlib.sha256(path.read_bytes()).hexdigest() != LOCK["weights_sha256"]:
        raise ValueError("TH.pt does not match the SP-NODE dynamics specification")
    state = torch.load(path, map_location="cpu", weights_only=True)["state"]
    model = TH(*(state[k] for k in ("mean", "std", "scale", "em", "es")))
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)
