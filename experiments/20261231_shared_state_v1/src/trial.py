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


from latent import K, fit, trend, world, quartet, prices
from model import relative, restore_quote

T = 32
L = T * K
GAIN = 12.0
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
        layers = []
        for n, d in enumerate((1, 2, 4, 8)):
            layers.extend(
                [nn.Conv1d(4 if not n else 48, 48, 3, padding=d, dilation=d), nn.SiLU()]
            )
        self.f = nn.Sequential(*layers, nn.Conv1d(48, K, 1))
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def frame(self):
        d = self.dirs.double()
        q = self.q.double()
        # Re-orthogonalize after buffer roundoff.
        d = d - q @ (q.T @ d)
        d = d - q @ (q.T @ d)
        b, r = torch.linalg.qr(d)
        ensure(r.diag().abs().min() > 1e-6, "rank")
        return (b * r.diag().sign()).float()

    def shift(self, c):
        x = (c @ self.u).view(-1, T, 4)
        tokens = torch.cat((x[..., :1], x[..., 1:] - x[..., :1]), 2)
        return self.f(tokens.transpose(1, 2)).transpose(1, 2).flatten(1)

    def encode(self, c, b, arm):
        if arm == "P":
            return c
        return c + (self.r / GAIN) * (self.shift(c) @ b.T)

    def decode(self, z, b, arm):
        if arm == "P":
            return z
        return z - (self.r / GAIN) * (self.shift(z) @ b.T)

    def logits(self, z, b):
        return (((z - self.m) @ b) * (GAIN / self.r)).view(-1, T, K)


def loss(w, c, b, arm, goal):
    scores = w.logits(w.encode(c, b, arm), b)
    return -(goal * scores.log_softmax(2)).sum(2).mean()


def train(w, c, y, seed, arm):
    order = torch.Generator().manual_seed(seed + 67100)
    opt = torch.optim.AdamW(w.parameters(), lr=0.002)
    curve = []
    for i in range(STEPS):
        if i % 64 == 0:
            index = torch.randperm(len(c), generator=order).view(64, 128)
        j = index[i % 64]
        opt.zero_grad(set_to_none=True)
        l = loss(w, c[j], w.frame(), arm, y[j])
        l.backward()
        torch.nn.utils.clip_grad_norm_(w.parameters(), 1.0, error_if_nonfinite=True)
        for group in opt.param_groups:
            group["lr"] = 0.002 * (0.55 + 0.45 * math.cos(math.pi * i / STEPS))
        opt.step()
        if (i + 1) % 128 == 0 or not i:
            curve.append([i + 1, float(l.detach())])
    return curve


def boundary(p):
    # Three bars on either side required. All scores use the same contrast.
    t = np.arange(3, 30)
    v = p.cumsum(1)
    a = v[:, t - 1] / t[None, :, None]
    b = (v[:, [-1]] - v[:, t - 1]) / (32 - t)[None, :, None]
    effect = ((a - b) ** 2).sum(2) * (t * (32 - t) / 32)
    i = effect.argmax(1)
    return t[i], effect[np.arange(len(p)), i]


def roles(p, emit):
    if emit is None:
        return p[..., 0], p[..., 1]
    # Decode a state's tendency under balanced down/up contexts. No fitted probe.
    pos = emit[:, :2, 1]
    return p @ (pos.mean(1) * 2 - 1), p @ (pos[:, 0] - pos[:, 1])


def score(p, emit, cut, side, addr):
    critical = max(np.quantile(boundary(p[k])[1], 0.95) for k in ("cal", "cal_null"))
    later, late_power = boundary(p["late"])
    d, _ = roles(p["late"], emit)
    late = (
        (late_power > critical)
        & (abs(later - 29) <= 2)
        & (
            (
                d * np.where(np.arange(T) < later[:, None], 1.0, -1.0) * side[:, None]
            ).sum(1)
            > 0
        )
    )
    at, power = boundary(p["one"])
    direction, _ = roles(p["one"], emit)
    alignment = np.where(np.arange(T) < at[:, None], 1, -1)
    correct = (direction * alignment * side[:, None]).sum(1) > 0
    found = (power > critical) & (abs(at - cut) <= 2) & correct
    sign, chop = roles(p["combo"], emit)
    sign, chop = [
        np.take_along_axis(v, addr, 1).reshape(-1, 4, 8).mean(2) for v in (sign, chop)
    ]
    # If the first ramp goes up, block 2 is above block 4.
    high = sign[:, 0] - sign[:, 2]
    active = chop[:, 1] - chop[:, 3]
    yes = (high * active).reshape(-1, 4) * [1, -1, -1, 1] > 0
    return dict(
        turn=found.mean(),
        late=late.mean(),
        location=(abs(at - cut) <= 2).mean(),
        false_stable=(boundary(p["stable"])[1] > critical).mean(),
        false_wick=(boundary(p["wick"])[1] > critical).mean(),
        false_noise=(boundary(p["null"])[1] > critical).mean(),
        threshold=critical,
        combo=yes.mean(),
        four=yes.all(1).mean(),
        side=(high.reshape(-1, 4) * [1, 1, -1, -1] > 0).mean(),
        chop=(active.reshape(-1, 4) * [1, -1, 1, -1] > 0).mean(),
        posterior_tv_wick=np.abs(p["stable"] - p["wick"]).sum(2).max(1).mean() / 2,
    )


def direct(x):
    # Fixed arithmetic direction and sign-change score are disclosed controls.
    alt = (x != np.roll(x, 1, 1)).astype(float)
    alt[:, 0] = 0.5
    return np.stack([x, alt], 2)


@torch.no_grad()
def evaluate(net, mats, w, arm, par, short):
    b = w.frame()
    out = dict(
        orth=float((w.u.T @ b).abs().max()),
        frame=float((b.T @ b - torch.eye(L)).abs().max()),
    )
    history = {}
    teachers = {}
    raw_control = {}
    truth = {}
    audit = {}
    q, s, cut, side = world(1024, 33504, "one")
    a, x, _, _ = world(1024, 33505, "constant")
    wick = a.copy()
    wick[np.arange(len(a)), np.arange(len(a)) % T, 1] += 12
    mix, ms, addr = quartet(512, 33506)
    rng = np.random.default_rng(33510)
    late = (
        side[:, None]
        * np.where(np.arange(T) < 29, 1, -1)
        * np.where(rng.random((len(a), T)) < 0.065, -1, 1)
    )

    cases = {
        "late": (prices(late, rng, broad=True), late),
        "cal_null": world(2048, 33511, "null")[:2],
        "one": (q, s),
        "stable": (a, x),
        "wick": (wick, x),
        "combo": (mix, ms),
        "null": world(1024, 33507, "null")[:2],
        "cal": world(2048, 33508, "constant")[:2],
        "ordinary": world(1024, 33509)[:2],
    }
    for k, (q0, s0) in cases.items():
        prob, ll = trend(s0, par)
        ll0 = trend(s0, short)[1]
        teachers[k] = prob
        raw_control[k] = direct(s0)
        stat = []
        cache = []
        quotes = []
        for qt in torch.from_numpy(q0).split(128):
            c, y = basic(qt, net, mats)
            z = w.encode(c, b, arm)
            rec = w.decode(z, b, arm)
            old, new = net.readback(c, mats), net.readback(rec, mats)
            _, valid, anchor, scale = relative(qt, torch.full((len(qt),), 32))
            p0, p1 = (restore_quote(v, valid, anchor, scale) for v in (old, new))
            raw_hat = (c @ w.u).reshape(-1, 32, 4)
            ok = ((p0 - qt).abs() < 0.5).all(2)
            now = ((p1 - qt).abs() < 0.5).all(2)
            stat.append(
                [
                    float(t)
                    for t in (
                        (rec - c).abs().max(),
                        (new - old).abs().max(),
                        (p1 - p0).abs().max(),
                        (p0 - qt).abs().mean(),
                        (p1 - qt).abs().mean(),
                        ok.float().mean(),
                        now.float().mean(),
                        (ok & ~now).float().mean(),
                        (
                            (raw_hat[..., 3] - raw_hat[..., 0]).sign()
                            == (qt[..., 3] - qt[..., 0]).sign()
                        )
                        .float()
                        .mean(),
                        (raw_hat - y).abs().mean(),
                        (z - c).norm(dim=1).mean() / w.r,
                    )
                ]
            )
            cache.append(w.logits(z, b).softmax(2).numpy())
            quotes.append(torch.stack([p0, p1], 1).numpy())
        if k in ("stable", "wick"):
            truth[k] = np.concatenate(quotes)
        history[k] = np.concatenate(cache)
        f = np.array(stat)
        audit[k] = dict(
            maxima=f[:, :3].max(0).tolist(),
            means=f[:, 3:].mean(0).tolist(),
            bits_over_iid_state=float((ll - ll0).mean()),
            tv=float(np.abs(history[k] - prob).sum(2).mean() / 2),
        )
    d = truth["wick"] - truth["stable"]
    at = np.arange(len(a)) % T
    response = d[np.arange(len(a)), :, at, 1]
    d[np.arange(len(a)), :, at, 1] = 0
    out.update(
        impulse=dict(
            target=response.mean(0).tolist(),
            half=(abs(response - 12) < 0.5).mean(0).tolist(),
            other=np.abs(d).max((2, 3)).mean(0).tolist(),
        ),
        audit=audit,
    )
    for key, val in [("z", history), ("exact", teachers)]:
        out[key] = score(val, par[2], cut, side, addr)
    # Exact raw arithmetic chart baseline, used for diagnosis only.
    out["raw"] = score(raw_control, None, cut, side, addr)
    return out


def main(folder, seed, arm, path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release = verify()
    torch.manual_seed(seed)
    net = restore(folder, seed).eval().requires_grad_(False)
    mats = net.joint.matrices()
    h = net.joint.unpack(torch.eye(CONTENT), mats)
    base = tape(1024, 900000)
    cal, x = basic(base, net, mats)
    w = Write(cal, *frame_input(h, cal, x))
    init = fingerprint(net, w)
    q, s, _, _ = world(8192, 85939)
    c = torch.cat([basic(t, net, mats)[0] for t in torch.from_numpy(q).split(128)])
    observed = np.sign(q[..., 3] - q[..., 0])
    ensure(np.array_equal(observed, s), "prices")
    s = observed
    short, trace0 = fit(s, seed, False)
    par, trace = (short, trace0) if arm == "I" else fit(s, seed)
    # The latent learner sees no generating variables.
    goal, _ = trend(s, par)
    print("fit", trace[0], trace[-1], flush=True)
    curve = train(w, c, torch.from_numpy(goal).float(), seed, arm)
    out = evaluate(net, mats, w, arm, par, short)
    out.update(
        seed=seed,
        arm=arm,
        release=release,
        initial=init,
        end=fingerprint(net, w),
        data=hashlib.sha256(q.tobytes()).hexdigest(),
        trace=trace,
        parameters=[v.tolist() for v in par],
        curve=curve,
    )
    import json

    save(path, json.loads(json.dumps(out, default=lambda x: x.item(), allow_nan=False)))


if __name__ == "__main__":
    ensure(sys.argv[3] in ("P", "I", "A"), "arm")
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
