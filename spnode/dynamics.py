"""Frozen 5 s affine flows and their log-scale derivatives. No observer labels."""
import json
from pathlib import Path

import torch

from core.data import F
from core.lptn import PhysicsLPTN
from core.sindy import SINDy, terms
from th.model import TH, zoh

ARCHIVE = Path(__file__).resolve().parents[1] / "artifacts" / "folds"


def frozen_th(fold, seed):
    split = json.loads((ARCHIVE / "splits.json").read_text(encoding="utf8"))[fold]
    saved = torch.load(ARCHIVE / fold / str(seed) / "TH.pt",
                       weights_only=True, map_location="cpu")
    if set(saved["train"]) != set(split["train"]) or set(saved["train"]) & set(split["validation"]):
        raise ValueError("Wrong training profiles in TH checkpoint")
    d = saved["state"]
    # Stored candidate statistics contain six extras. TH uses power and coolant slope.
    for k in ("em", "es"):
        d[k] = d[k][[0, 3]]
    model = TH(*(d[k] for k in ("mean", "std", "scale", "em", "es")))
    model.load_state_dict(d)
    return model.eval().requires_grad_(False), split


def boundary_rates(model, u, capacity):
    """Per-node coefficients multiplying ambient and coolant in the original ODE."""
    if isinstance(model, TH):
        gb = model.coefficients(u)[2]
        return gb / capacity[:, None]
    if isinstance(model, PhysicsLPTN):
        speed = u[..., F["w"]]
        g = model.conductances(speed, model.params())
        zero = torch.zeros_like(speed)
        air = torch.stack((g["g_pa"], zero, zero, g["g_wa"]), -1)
        coolant = torch.stack([g[k] for k in ("g_pc", "g_yc", "g_tc", "g_wc")], -1)
        return torch.stack((air, coolant), -1) / capacity[:, None]
    if isinstance(model, SINDy):
        rates = u.new_zeros(*u.shape[:-1], 4, 2)
        for i in range(4):
            for c, (_, kind, j, mod, _) in zip(model.coef[i], terms(i)):
                if kind == "diff" and isinstance(j, str):
                    rates[..., i, F[j]] += c * (u[..., F[mod]] if mod else 1)
        return rates
    raise TypeError(type(model))


def generators(model, blocks):
    """One episode per call. The TH memory starts fresh even for a warm restart."""
    u = torch.as_tensor(blocks, dtype=torch.float64)[None]
    u = model.prepare(u)[0] if isinstance(model, TH) else u[..., :10]
    A, b, capacity = model.system(u)
    gb = boundary_rates(model, u, capacity)[0]
    A, b = A[0], b[0]
    M = u.new_zeros(len(blocks), 5, 5)
    M[:, :4, :4], M[:, :4, 4] = A, b
    directions = u.new_zeros(len(blocks), 3, 5, 5)
    # Each group has one common multiplicative perturbation, preserving directed edges.
    off = A - torch.diag_embed(A.diagonal(dim1=-2, dim2=-1))
    directions[:, 0, :4, :4] = off - torch.diag_embed(off.sum(-1))
    directions[:, 1, :4, :4] = -torch.diag_embed(gb.sum(-1))
    directions[:, 1, :4, 4] = (gb * u[0, :, None, :2]).sum(-1)
    # Includes both the affine and the temperature-dependent part of copper loss.
    directions[:, 2] = M - directions[:, 0] - directions[:, 1]
    return M, directions


@torch.inference_mode()
def flow(model, blocks):
    """Return Phi, affine offset, and Fréchet maps acting on [T_previous, 1]."""
    M, directions = generators(model, blocks)
    phi, offset = zoh(M[:, :4, :4], M[:, :4, 4])
    maps = []
    for a, e in zip(M.split(1024), directions.split(1024)):
        z = a.new_zeros(len(a), 3, 10, 10)
        z[..., :5, :5] = z[..., 5:, 5:] = a[:, None]
        z[..., :5, 5:] = e
        maps.append(torch.matrix_exp(5 * z)[..., :4, 5:].contiguous())
    return phi.numpy(), offset.numpy(), torch.cat(maps).numpy()
