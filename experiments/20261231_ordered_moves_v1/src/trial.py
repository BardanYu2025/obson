"""Couple the encoder, the inverse used for prices and a linear structural decoder."""

from pathlib import Path
import sys, math, time, hashlib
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


def basis(h, c):
    # h is the unpacked identity (content x time x width).
    x = torch.einsum("bc,ctd->btd", c[0], h)
    v = torch.linalg.lstsq(
        x.flatten(0, 1).double(), c[1][..., 3].flatten().double(), driver="gelsd"
    ).solution
    u = h.double() @ v
    q, r = torch.linalg.qr(u)
    ensure(torch.diag(r).abs().min() > 1.0e-6, "rank")
    return u.float(), q.float()


from contrast import (
    OMEGA,
    LAGS,
    law,
    calibrate,
    contrast,
    score,
    triple,
    features,
    walk,
    edit,
    log_path,
)

ARMS = ("P", "M", "J", "C")
STEPS = (0, 128, 512, 1024, 1536, 2048)
K = OMEGA.shape[1] * 2 * len(LAGS)


def torch_law(x, target):
    omega = torch.as_tensor(OMEGA, dtype=x.dtype)
    values = []
    for d in LAGS:
        r = (x[:, d:] - x[:, :-d]) / math.sqrt(d)
        a, b = r[:, :-d, None] * omega[0], r[:, d:, None] * omega[1]
        j = torch.cat(((a + b).cos().mean(1), (a + b).sin().mean(1)), 1)
        u, v = a.cos().mean(1), a.sin().mean(1)
        s, t = b.cos().mean(1), b.sin().mean(1)
        p = torch.cat((u * s - v * t, u * t + v * s), 1)
        values.append(dict(J=j, M=p, C=j - p)[target])
    return torch.stack(values, 1)


class Couple(nn.Module):
    def __init__(self, u, q, c):
        super().__init__()
        self.register_buffer("u", u)
        self.register_buffer("q", q)
        self.register_buffer("center", c.mean(0))
        self.register_buffer("rho", ((c - self.center).square().sum(1).mean()).sqrt())
        self.directions = nn.Parameter(torch.randn(CONTENT, K) / math.sqrt(CONTENT))
        self.pair = nn.Sequential(
            nn.Linear(2, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU()
        )
        self.fuse = nn.Sequential(
            nn.Linear(48 * len(LAGS), 96), nn.SiLU(), nn.Linear(96, K)
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def frame(self):
        w = self.directions - self.q @ (self.q.T @ self.directions)
        b, r = torch.linalg.qr(w)
        # Deterministic sign; the factorization must retain full column rank.
        ensure(r.diagonal().abs().min() > 1e-5, "direction rank")
        return b * r.diagonal().sign()

    def shift(self, c, arm):
        if arm == "P":
            return c.new_zeros((len(c), K))
        s = c @ self.u
        # Both increments are estimated from the saved representation.
        vals = []
        for d in LAGS:
            x = (s[:, d:] - s[:, :-d]) / math.sqrt(d)
            a = torch.stack([x[:, :-d], x[:, d:]], 2)
            vals.append(self.pair(a).mean(1))
        return self.fuse(torch.cat(vals, 1))

    def encode(self, c, b, arm):
        return c + self.rho * (self.shift(c, arm) @ b.T)

    def decode(self, z, b, arm):
        return z - self.rho * (self.shift(z, arm) @ b.T)

    def read(self, z, b):
        return (z - self.center) @ b / self.rho


def settings(q):
    return calibrate(law(log_path(q.numpy())[..., 3]))


def target(stats, mode, x):
    key = "C" if mode == "P" else mode
    m, d = [torch.from_numpy(v).float() for v in stats[key]]
    a = torch_law(x[:, :, 3], key)
    return ((a - m) / d).flatten(1) / math.sqrt(len(LAGS))


def setup(seed, folder):
    torch.manual_seed(seed)
    net = restore(folder, seed).eval().requires_grad_(False)
    mats = net.joint.matrices()
    h = net.joint.unpack(torch.eye(CONTENT), mats)
    t = tape(1024, 880000)
    c, x = basic(t, net, mats)
    w = Couple(*basis(h, (c, x)), c)
    return net, mats, w, settings(t)


def update(w, c, x, arm, stats, opt, i):
    opt.zero_grad(set_to_none=True)
    b = w.frame()
    z = w.encode(c, b, arm)
    y = w.read(z, b)
    wanted = target(stats, arm, x)
    loss = (y - wanted).square().sum(1).mean()
    ensure(torch.isfinite(loss), "nonfinite")
    loss.backward()
    for group in opt.param_groups:
        group["lr"] = 0.002 * (0.55 + 0.45 * math.cos(math.pi * i / STEPS[-1]))
        torch.nn.utils.clip_grad_norm_(group["params"], 1, error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def measure(net, mats, w, arm, stats, t, final=False):
    b = w.frame()
    check = (b.T @ b - torch.eye(K)).abs().max().item()
    orth = (w.u.T @ b).abs().max().item()
    rows = []
    enc = []
    for q in t.split(128):
        c, x = basic(q, net, mats)
        z = w.encode(c, b, arm)
        back = w.decode(z, b, arm)
        y0, y = net.readback(c, mats), net.readback(back, mats)
        p = w.read(z, b)
        goal = target(stats, arm, x)
        rows.append(
            [
                float((back - c).abs().max()),
                float((y - y0).abs().max()),
                float((z - c).norm(dim=1).max() / w.rho),
                float((p - goal).square().sum(1).mean()),
                float(goal.square().sum(1).mean()),
                float((x - y0).abs().mean()),
                float((x - y).abs().mean()),
            ]
        )
        raw_z = (z - w.center) / w.rho
        residual = (c - w.center) / w.rho - ((c - w.center) @ b / w.rho) @ b.T
        err = (
            raw_z.square().sum(1) - p.square().sum(1) - residual.square().sum(1)
        ).abs()
        ensure(err.max() < 1e-4 * (1 + raw_z.square().sum(1).max()), "pythagoras")
        enc.append((raw_z, p, c, wanted_c(x, stats)))
    a = np.array(rows)
    ensure(np.isfinite(a).all() and len(t) % 128 == 0, "panel")
    result = dict(
        frame=check,
        orth=orth,
        maxima=a.max(0)[:3].tolist(),
        averages=a.mean(0)[3:].tolist(),
    )
    if final:
        zs = {
            n: torch.cat([g[i] for g in enc]).numpy()
            for i, n in enumerate(("record", "linear", "parent", "oracleC"))
        }
        zs.update(features(t.numpy(), LAGS, stats))
        for name, d in [("new", (3, 6)), ("same", LAGS)]:
            ans = contrast(triple(t.numpy(), d))
            result[name + "_sign"] = np.where(
                np.abs(ans) > 1e-11, np.sign(ans), 0.0
            ).tolist()
            result[name] = {k: score(v, ans).tolist() for k, v in zs.items()}
        result["inputs"] = hashlib.sha256(t.numpy().tobytes()).hexdigest()
    return result


def wanted_c(x, stats):
    return target(stats, "C", x)


def run(folder, seed, arm, path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ensure(seed in (873, 874) and arm in ARMS and not path.exists(), "identity")
    release = verify()
    net, mats, w, stats = setup(seed, folder)
    start = fingerprint(net, w)
    opt = torch.optim.AdamW(
        [
            dict(params=[w.directions]),
            dict(params=[*w.pair.parameters(), *w.fuse.parameters()]),
        ],
        weight_decay=0.01,
        foreach=False,
    )
    digest = hashlib.sha256()
    curve = {}
    start_time = time.perf_counter()
    for i in range(1 + STEPS[-1]):
        if i:
            q = tape(48, 881000 + i)
            digest.update(q.numpy().tobytes())
            c, x = basic(q, net, mats)
            update(w, c, x, arm, stats, opt, i)
        if i in STEPS:
            curve[i] = measure(net, mats, w, arm, stats, tape(512, 890000))
            print(i, curve[i], flush=True)
    # Score after all parameters and all choices are locked. Independent generators.
    scores = {}
    for name, t in [
        (
            "ordinary",
            tape(16384, 890001)[np.random.default_rng(890003).permutation(16384)],
        ),
        ("equal", torch.from_numpy(walk(16384, 890002))),
        ("edited", torch.from_numpy(edit(walk(16384, 890002)))),
    ]:
        scores[name] = measure(net, mats, w, arm, stats, t, True)
    save(
        path,
        dict(
            seed=seed,
            arm=arm,
            release=release,
            parent=sha(folder / f"{seed}-warm.pt"),
            init=start,
            identity=digest.hexdigest(),
            parameters=sum(v.numel() for v in w.parameters()),
            seconds=time.perf_counter() - start_time,
            curve=curve,
            scores=scores,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
