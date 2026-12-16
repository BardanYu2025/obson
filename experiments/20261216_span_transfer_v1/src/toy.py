"""Only synthetic input is accepted. The market branch never imports this module."""

import argparse
import hashlib
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .common import OUT, PLAN as P, save, sha, verify
from .candles import random_path
from .measure import compare, pairmean


def segments(ohlc):
    return ohlc[:, torch.tensor(P["starts"])[:, None] + torch.arange(128)]


def coordinate(q, seen):
    # Normalize only over visible values in the support. Flat input is legal.
    high = q[..., 1].masked_fill(~seen, -torch.inf).amax(-1, keepdim=True)
    low = q[..., 2].masked_fill(~seen, torch.inf).amin(-1, keepdim=True)
    return (
        (2 * q - (high + low)[..., None]) / (high - low).clamp_min(1e-5)[..., None]
    ) * seen[..., None]


def samples(q, mask):
    y = coordinate(q, mask)
    c = y[..., 3]
    idx = torch.arange(128)
    delayed = c[..., (idx[:, None] - torch.tensor([1, 4, 16, 32])).clamp_min(0)]
    return torch.cat((y, c[..., None] - delayed, mask[..., None].float()), -1)


def profiles(c, ordered):
    # Discrete inverse distributions, at fixed midpoint ranks; no threshold labels.
    result = []
    for width in P["scales"]:
        span = c.unfold(-1, width if ordered else 1, 1)
        m = span.shape[-2]
        ix = ((2 * torch.arange(P["ranks"]) + 1) * m) // (2 * P["ranks"])
        for v in (span.amin(-1), span.amax(-1)):
            result.append(v.sort(-1).values[..., ix])
    return torch.cat(result, -1)


class Bank(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU()
        )
        self.merge = nn.Sequential(
            nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 32), nn.LayerNorm(32)
        )
        self.coarse = nn.Linear(32, 32)
        self.curve = nn.Linear(32, len(P["scales"]) * P["ranks"] * 2)
        self.shift = nn.Linear(32, 8, bias=False)

    def encode(self, q, mask=None):
        if mask is None:
            mask = torch.ones_like(q[..., 0], dtype=torch.bool)
        x = self.stem(samples(q, mask))
        v = (x * mask[..., None]).unflatten(-2, (4, 32)).sum(-2)
        count = mask.unflatten(-1, (4, 32)).sum(-1, keepdim=True).clamp_min(1)
        return self.merge((v / count).flatten(-2)).half().float()


def losses(m, q, step, arm):
    a, b = segments(q[:, :512]), segments(q[:, 1:])
    both = torch.cat([a, b])
    y = coordinate(both, torch.ones_like(both[..., 0], dtype=torch.bool))
    x = m.encode(both)
    path = y.reshape(len(y), 8, 8, 16, 4)
    chart = torch.stack(
        [
            path[..., 0, 0],
            path[..., 1].amax(-1),
            path[..., 2].amin(-1),
            path[..., -1, 3],
        ],
        -1,
    )
    price = F.l1_loss(m.coarse(x), chart.flatten(-2))
    curve = F.l1_loss(m.curve(x), profiles(y[..., 3], arm == "span"))
    before, after = x.chunk(2)
    u, v = chart[..., 3].chunk(2)
    delta = F.smooth_l1_loss(m.shift(after - before), v - u)
    # Two complementary views see no common OHLC or reference value.
    mask = ((torch.arange(128) - step) % 4 < 2).expand_as(b[..., 0])
    two = m.encode(torch.cat([b, b]), torch.cat([mask, ~mask]))
    p, r = F.normalize(two, dim=-1).chunk(2)
    # Compare the same address across parents. A location-only key is useless.
    scores = torch.einsum("bkd,ckd->kbc", p, r) / 0.12
    target = torch.arange(len(q)).expand(8, -1)

    def ce(w):
        return F.cross_entropy(w.flatten(0, 1), target.flatten())

    match = (ce(scores) + ce(scores.transpose(-1, -2))) / 2
    parts = torch.stack([price, curve, delta, match])
    weights = parts.new_tensor(P["weight"])
    return parts @ weights / weights.sum(), parts


def digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def create(seed):
    torch.manual_seed(seed)
    return Bank()


def fit(seed, arm, folder):
    model = create(seed)
    initial = digest(model)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=0.01, foreach=False)
    gen = torch.Generator().manual_seed(P["train"])
    stream = hashlib.sha256()
    hist = []
    for i in range(P["updates"]):
        step = i + 1
        warm = P["warmup"]
        ref = (
            step / warm
            if step <= warm
            else 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (P["updates"] - warm))
        )
        opt.param_groups[0]["lr"] = P["lr"] * ref
        q = random_path(gen, P["batch"], 513)
        stream.update(q.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        loss, parts = losses(model, q, i, arm)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(
            model.parameters(), P["clip"], error_if_nonfinite=True
        )
        opt.step()
        hist.append([*parts.detach().tolist(), float(norm)])
        if step % 256 == 0:
            print(seed, arm, step, np.mean(hist[-64:], 0).round(4), flush=True)
    filename = folder / (arm + ".pt")
    with filename.open("xb") as streamfile:
        torch.save(
            dict(
                state=model.state_dict(),
                optimizer=opt.state_dict(),
                step=step,
                generator=gen.get_state(),
                hist=hist,
            ),
            streamfile,
        )
    return dict(
        sha256=sha(filename),
        initial=initial,
        final=digest(model),
        inputs=stream.hexdigest(),
        parameters=sum(m.numel() for m in model.parameters()),
        first64=np.mean(hist[:64], 0).tolist(),
        last64=np.mean(hist[-64:], 0).tolist(),
    )


@torch.no_grad()
def representations(models, seed, total):
    gen = torch.Generator().manual_seed(seed)
    closes = []
    stored = {k: [] for k in models}
    for i in range(0, total, 32):
        q = random_path(gen, min(32, total - i), 513)[:, 1:]
        closes.append(q[:, :, 3].numpy())
        v = segments(q)
        for k, m in models.items():
            z = m.encode(v).flatten(1).half().numpy()
            if z.shape != (len(q), 256) or not np.isfinite(z).all():
                raise ArithmeticError()
            stored[k].append(z)
    c = np.concatenate(closes)
    return c, {
        **{k: np.concatenate(z) for k, z in stored.items()},
        "pairmean": pairmean(c),
    }


def evaluate(seed, folder, meta):
    from .common import load

    header = load(folder / "fitted.json")
    if header["release"] != meta:
        raise ValueError("release")
    models = {"zero": create(seed)}
    for arm in P["arms"]:
        spec = header["info"][arm]
        model = create(seed)
        f = folder / (arm + ".pt")
        if spec["initial"] != digest(model) or sha(f) != spec["sha256"]:
            raise ValueError("state")
        payload = torch.load(f, map_location="cpu", weights_only=True)
        if payload["step"] != P["updates"]:
            raise ValueError("step")
        model.load_state_dict(payload["state"], strict=True)
        opt = torch.optim.AdamW(model.parameters(), foreach=False)
        opt.load_state_dict(payload["optimizer"])
        if digest(model) != spec["final"] or any(
            int(v["step"]) != P["updates"] for v in opt.state.values()
        ):
            raise ValueError("restore")
        models[arm] = model.eval()
    c, b = representations(models, P["calibration"], P["n_cal"])
    t, u = representations(models, P["dev"], P["n_eval"])
    groups = np.arange(len(t)) % P["blocks"]
    scores = {
        m: compare(
            c,
            t,
            b,
            u,
            groups,
            m,
            ["zero", "pairmean"] + (["marginal"] if m == "span" else []),
        )
        for m in P["arms"]
    }
    save(
        folder / "results.json",
        dict(verified_restore=True, release=meta, scores=scores),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit", "read"])
    parser.add_argument("seed", type=int, choices=P["seeds"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = verify()
    folder = OUT / str(args.seed)
    if args.action == "read":
        evaluate(args.seed, folder, meta)
        return
    folder.mkdir(exist_ok=False)
    info = {arm: fit(args.seed, arm, folder) for arm in P["arms"]}
    for k in ("inputs", "parameters", "initial"):
        if len({v[k] for v in info.values()}) != 1:
            raise ValueError(k)
    save(folder / "fitted.json", dict(release=meta, info=info))


if __name__ == "__main__":
    main()
