"""Train the internal dynamics of SP-NODE in a new output directory."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from .model import ROOT, DATA, LOCK, BASIS, TH, record
from .solver import Adam, Schedule, trajectory


def fresh(profiles):
    u = torch.from_numpy(np.vstack([p["u"] for p in profiles]))
    means, stds = u.mean(0), u.std(0, correction=0)
    scale = u[:, BASIS].square().mean(0).sqrt()
    model = TH(means[:10], stds[:10], scale, means[10:], stds[10:])
    # Exact pre-training draws from seed 11, independent of legacy module creation order.
    initial = torch.load(ROOT / "init11.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in initial:
                p.copy_(initial[name])
            elif name != "history.logits":
                p.zero_()
    model.history.requires_grad_(False)
    return model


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


def batches(profiles, size):
    ordered = sorted(profiles, key=lambda p: len(p["u"]))
    return [pack(ordered[i:i+size]) for i in range(0, len(profiles), size)]


def optimize(m, steps, joint=False):
    parts = dict(capacity=[m.log_capacity], history=[m.history.logits],
                 adaptive=m.history.mod.parameters(), content=m.history.net.parameters(),
                 shared=m.shared.parameters(), internal=m.internal.parameters(),
                 boundary=m.boundary.parameters(), loss=m.loss.parameters(),
                 current=m.side["current"].parameters(), power=m.side["loss"].parameters())
    rates = dict(capacity=.008, history=.055, internal=.005, boundary=.005, loss=.005)
    groups = []
    for name, values in parts.items():
        params = [p for p in values if p.requires_grad]
        if params:
            lr = rates.get(name, .004) * (.28 if joint and name != "history" else 1.)
            groups.append(dict(params=params, lr=lr))
    opt = Adam(groups)
    return opt, Schedule(opt, steps)


def update(m,opt,lr,u,y,weights,mask=None):
    opt.zero_grad(set_to_none=True)
    pred=trajectory(m,u,y[:,0])
    residual=pred-y[:,1:]
    if mask is not None:
        err=(residual.square().mean(-1)*mask).sum(1)/mask.sum(1)
    else:
        err=residual.square().mean((1,2))
    loss=weights@err
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),10.,error_if_nonfinite=True)
    opt.step()
    lr.step()
    return loss.item(),norm.item()


def windows(model, ps, seed):
    b = pack(ps)
    with torch.no_grad():
        features = model.prepare(b["u"])[0]
    opt, lr = optimize(model, 1200)
    rng = np.random.default_rng(seed)
    lengths = np.array(b["n"])
    seen = [np.zeros(n, bool) for n in lengths]
    stages = []
    for size in (256, 512, 1024):
        losses = []
        for _ in range(400):
            ids = rng.integers(len(ps), size=6)
            starts = rng.integers(np.maximum(0, lengths[ids] - size) + 1)
            for idx, t0 in zip(ids, starts):
                seen[idx][t0:t0+size] = True
            i = torch.tensor(ids[:, None])
            t = torch.tensor(starts[:, None]) + torch.arange(size+1)
            mask = b["mask"][i, t[:, :-1]] if min(lengths[ids]) < size else None
            losses.append(update(model, opt, lr, features[i, t[:, :-1]], b["y"][i, t],
                                 torch.ones(6) / 6, mask))
        z = np.array(losses)
        stages.append(dict(size=size, mse50=z[-50:, 0].mean(), clip=(z[:, 1] > 10).mean(),
                           unique=sum(int(x.sum()) for x in seen),
                           trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)))
        print(stages[-1], flush=True)
    return stages


def train(output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    seed = LOCK["seed"]
    torch.manual_seed(seed)
    split = (DATA / "manifests" / "splits.json").read_bytes()
    if hashlib.sha256(split).hexdigest() != LOCK["splits_sha256"]:
        raise ValueError("The input split differs from the locked TH run")
    ids = json.loads(split)["train"]
    output.mkdir(parents=True, exist_ok=False)
    weights = output / "TH.pt"
    ps = [record(i) for i in ids]
    model = fresh(ps)
    stages = windows(model, ps, seed)
    model.history.requires_grad_(True)
    bs = batches(ps, 6)
    count = sum(len(p["u"]) for p in ps)
    for b in bs:
        b["weights"] = len(bs) * torch.tensor([.5 * n / count + .5 / len(ps) for n in b["n"]])
    opt, lr = optimize(model, 100 * len(bs), joint=True)
    order = np.random.default_rng(seed + 1)
    curve = []
    for epoch in range(1, 101):
        losses = []
        for j in order.permutation(len(bs)):
            b = bs[j]
            loss, _ = update(model, opt, lr, b["u"], b["y"], b["weights"], b["mask"])
            losses.append(loss)
        curve.append(float(np.mean(losses)))
        if epoch % 10 == 0:
            print(epoch, curve[-1], flush=True)
    meta = dict(name="TH", seed=seed, epoch=100, train=ids, fold="all",
                parameters=sum(p.numel() for p in model.parameters()), intervals=count)
    torch.save(dict(meta, state=model.state_dict()), weights)
    weights.with_suffix(".json").write_text(json.dumps(
        dict(meta, windows=stages, epoch_mse=curve), indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for the reproduced checkpoint and log")
    train(parser.parse_args().output)
