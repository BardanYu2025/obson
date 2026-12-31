"""Couple the encoder, the inverse used for prices and a linear structural decoder."""

from pathlib import Path
import sys, math, hashlib
import numpy as np
import torch
from torch import nn
from base import ROOT, sha, read, ensure, save
from network import Screen
from model import CONTENT
from paths import tape, raw


def verify():
    for name, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / name) == h, name)
    return sha(ROOT / "release.json")


def restore(folder, seed):
    meta = read(ROOT / "configs/parents.json")[str(seed)]
    path = folder / f"{seed}-warm.pt"
    ensure(sha(path) == meta["checkpoint"], "synthetic parent")
    weights, _ = torch.load(path, weights_only=True, map_location="cpu")
    for name in ("beta", "adjust"):
        ensure(torch.count_nonzero(weights.pop(name)) == 0, "unused control")
    net = Screen()
    net.load_state_dict(weights, strict=True)
    for layer in net.encoder:
        layer.router.requires_grad_(False)
    return net


def fingerprint(net, head):
    return hashlib.sha256(
        b"".join(
            t.detach().numpy().tobytes() for m in (net, head) for t in m.parameters()
        )
    ).hexdigest()


def basic(q, net, mats):
    x = raw(q)
    z = net.write(x, mats)[0]
    return z, x


from challenge import generate, compare
from model import relative, restore_quote

T = 32
L = 96
GAIN = 2.0
STEPS = 1024


def frame_input(h, c, x):
    features = torch.einsum("bc,ctd->btd", c, h)
    v = torch.linalg.lstsq(
        features.flatten(0, 1).double(), x.flatten(0, 1).double(), driver="gelsd"
    ).solution
    u = (h.double() @ v).flatten(1)
    left, s, _ = torch.linalg.svd(u, full_matrices=False)
    ensure(CONTENT - len(s) >= L, "not enough space")
    return u.float(), left.float()


class Write(nn.Module):
    def __init__(self, c, u, q):
        super().__init__()
        self.register_buffer("u", u)
        self.register_buffer("q", q)
        self.register_buffer("m", c.mean(0))
        self.register_buffer("r", (c - self.m).square().sum(1).mean().sqrt())
        self.dirs = nn.Parameter(torch.randn(CONTENT, L) / math.sqrt(CONTENT))
        self.combine = nn.Sequential(
            nn.Linear(18, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, L)
        )
        self.key = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 8))
        self.mark = nn.Sequential(nn.Linear(17, 64), nn.SiLU(), nn.Linear(64, 12))
        # Exact parent at the start. Random representation control uses same hidden features below.
        self.gain = nn.Parameter(torch.tensor(0.0))

    def frame(self):
        d = self.dirs.double()
        q = self.q.double()
        # Re-orthogonalize after buffer roundoff.
        d = d - q @ (q.T @ d)
        d = d - q @ (q.T @ d)
        b, r = torch.linalg.qr(d)
        ensure(r.diag().abs().min() > 1e-6, "rank")
        return (b * r.diag().sign()).float()

    def shift(self, c, random=False):
        x = (c @ self.u).view(-1, T, 4)
        one = []
        for width in (1, 4):
            h, v = fields(x, width)
            out = self.combine(torch.cat((h, v), 2))
            one.append(out.mean(1))
        return (0.5 if random else self.gain * 0.5) * (one[0] + one[1])

    def encode(self, c, b, arm):
        if arm == "P":
            return c
        return c + (self.r / GAIN) * (self.shift(c, arm == "R") @ b.T)

    def decode(self, z, b, arm):
        if arm == "P":
            return z
        return z - (self.r / GAIN) * (self.shift(z, arm == "R") @ b.T)

    def read(self, z, b):
        return (z - self.m) @ b * (GAIN / self.r)


def fields(x, width):
    # Each address pairs its relative level with an ordered local strip.
    o = x[..., :1]
    h = o - o.mean(1, keepdim=True)
    h = h / (h.square().mean(1, keepdim=True) + 1).sqrt()
    length = T - width + 1
    local = x.unfold(1, width, 1).transpose(2, 3) - o[:, :length, None, :]
    v = torch.nn.functional.pad(local.flatten(2), (0, 16 - 4 * width))
    return h[:, :length], torch.cat((v, torch.full_like(v[..., :1], width / 4)), 2)


def margin(w, y, x, width, i, j):
    level, local = fields(x, width)
    a = w.key(level)
    b = w.mark(local)
    da = a[:, i] - a[:, j]
    db = b[:, i] - b[:, j]
    return ((da @ y.reshape(-1, 8, 12)) * db).sum(2)


def pairs(n):
    return torch.triu_indices(T - n + 1, T - n + 1, offset=n)


def loss(w, y, x, arm, g):
    losses = []
    for d in (1, 4):
        i, j = pairs(d)
        index = torch.randperm(i.numel(), generator=g)[:64]
        logits = margin(w, y, x, d, i[index], j[index])
        random_sign = 2 * torch.randint(0, 2, logits.shape, generator=g) - 1
        if arm == "S":
            logits = logits * random_sign
        losses.append(torch.nn.functional.softplus(-logits).mean())
    return sum(losses) * 0.5


def learn(w, c, x, seed, arm):
    g = torch.Generator().manual_seed(61000 + seed)
    opt = torch.optim.AdamW(w.parameters(), lr=0.002)
    curve = []
    for step in range(STEPS):
        if not step % 128:
            order = torch.randperm(len(c), generator=g).view(128, 64)
        j = order[step % 128]
        opt.zero_grad(set_to_none=True)
        b = w.frame()
        y = w.read(w.encode(c[j], b, arm), b)
        objective = loss(w, y, x[j], arm, g)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(w.parameters(), 1.0, error_if_nonfinite=True)
        for a in opt.param_groups:
            a["lr"] = 0.002 * (0.55 + 0.45 * math.cos(math.pi * (step + 1) / STEPS))
        opt.step()
        if not (step + 1) % 128 or not step:
            curve.append([step + 1, float(objective.detach()), float(w.gain.detach())])
    return curve


def ordinary(n, seed):
    # No hidden labels or shape templates for training.
    return tape(n, seed)


@torch.no_grad()
def evaluate(net, mats, w, arm):
    b = w.frame()
    result = {}
    for m, kind in enumerate(
        ("ordinary", "turn", "wick", "chop", "fixed_turn", "fixed_chop")
    ):
        if not m:
            q = ordinary(1024, 620150)
        else:
            q, _, _, _ = generate(620150 + m, 512, kind)
        stats = []
        ys = []
        losses = []
        locations = []
        for qt in q.split(128):
            c, x = basic(qt, net, mats)
            z = w.encode(c, b, arm)
            back = w.decode(z, b, arm)
            y = w.read(z, b)
            _, valid, anchor, scale = relative(qt, torch.full((len(qt),), 32))
            p0, p1 = [
                restore_quote(net.readback(v, mats), valid, anchor, scale)
                for v in (c, back)
            ]
            a0 = ((p0 - qt).abs() < 0.5).all(2)
            a1 = ((p1 - qt).abs() < 0.5).all(2)
            stats.append(
                [
                    float(t)
                    for t in (
                        (p1 - p0).abs().max(),
                        a0.float().mean(),
                        a1.float().mean(),
                        (a0 & ~a1).float().mean(),
                        (z - c).norm(dim=1).mean() / w.r,
                    )
                ]
            )
            if m:
                # Separately test the single edited chart position on original and recovered prices.
                def impact(p):
                    diff = (p[::2] - p[1::2]).abs().amax(-1)
                    return diff

                truth = impact(qt)
                changed = truth > 1.0e-7
                ok = []
                for u in (p0, p1):
                    err = ((u[::2] - u[1::2]) - (qt[::2] - qt[1::2])).abs().amax(-1)
                    ok.extend(
                        [
                            float((err[changed] < 0.5).float().mean()),
                            float((impact(u)[~changed] >= 0.5).float().mean()),
                        ]
                    )
                locations.append(ok)
                ideal = 1e4 * (qt / qt[:, 0:1, 0:1]).log()
                th, v = fields(ideal, 4)
                ref = (th * v).mean(1)
                fixed = (th * v.square()).mean(1)
                ys.append(
                    (
                        y,
                        c,
                        z,
                        x.flatten(1),
                        x[..., 3],
                        v.sum(1),
                        th.sum(1),
                        ref,
                        fixed,
                        w.shift(c, True),
                    )
                )
            else:
                losses.append(
                    [
                        float(
                            torch.nn.functional.softplus(
                                -margin(w, y, x, d, *pairs(d))
                            ).mean()
                        )
                        for d in (1, 4)
                    ]
                )
        st = np.array(stats)
        item = dict(max=float(st[:, 0].max()), means=st[:, 1:].mean(0).tolist())
        if m:
            item["localized"] = np.mean(locations, axis=0).tolist()
            for k, v in zip(
                (
                    "read",
                    "parent",
                    "stored",
                    "quote",
                    "close",
                    "bag",
                    "level",
                    "moment",
                    "square",
                    "isolated_transform",
                ),
                zip(*ys),
            ):
                item[k] = compare(torch.cat(v))
        else:
            item["objective"] = np.mean(losses, axis=0).tolist()
        result[kind] = item
    return result


def main(folder, seed, arm, path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release = verify()
    torch.manual_seed(seed)
    net = restore(folder, seed).eval().requires_grad_(False)
    mats = net.joint.matrices()
    h = net.joint.unpack(torch.eye(CONTENT), mats)
    cal, x = basic(tape(1024, 900000), net, mats)
    w = Write(cal, *frame_input(h, cal, x))
    init = fingerprint(net, w)
    q = ordinary(8192, 620140)
    c = torch.cat([basic(t, net, mats)[0] for t in q.split(128)])
    curve = learn(w, c, raw(q), seed, arm) if arm != "R" else []
    out = evaluate(net, mats, w, arm)
    save(
        path,
        dict(
            out=out,
            seed=seed,
            arm=arm,
            release=release,
            initial=init,
            end=fingerprint(net, w),
            data=hashlib.sha256(q.numpy().tobytes()).hexdigest(),
            curve=curve,
        ),
    )


if __name__ == "__main__":
    ensure(sys.argv[3] in ("P", "S", "A", "R"), "arm")
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
