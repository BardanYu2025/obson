"""Synthetic units. Only observable consecutive price data enter the writer."""

from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
from torch import nn
from base import ROOT, ensure, sha, read, save

T = 16
H = 8
ARMS = ("sum", "product", "content", "both", "unlinked")
SEEDS = (873, 874)
N = 640
BATCH = 128
ANCHOR = 10000
D = 4.0


def init():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p = ROOT / "release.json"
    for name, h in read(p)["files"].items():
        ensure(sha(ROOT / name) == h, name)
    return sha(p)


def legs(rng, n, stress=False):
    a = rng.integers(1, 4, (n, 4)) if not stress else rng.integers(4, 7, (n, 4))
    extra = rng.integers(0, 3, (n, 4, 2))
    sign = rng.choice([-1, 1], size=(n, 4))
    return a, extra, sign


def bars(a, extra, sign, spike=False):
    c = (a[:, :, None] * sign[:, :, None] * np.array([1, 0, -1, 0])).reshape(
        -1, T
    ) + ANCHOR
    o = np.roll(c, 1, axis=1)
    u, d = extra.repeat(4, axis=1).transpose(2, 0, 1)
    h = np.maximum(o, c) + u
    if spike:
        h[:, 14] += 19
    return np.stack([o, h, np.minimum(o, c) - d, c], -1)


def quotes(rng, n, stress=False):
    # The beginning price of the visible window is fixed independently of the hidden pair.
    a, e, sign = legs(rng, n, stress)
    g = sign[:, 0] * sign[:, 2]
    event = g * rng.choice([-1, 1], size=n, p=[0.125, 0.875])
    s = rng.choice([-1, 1], n)
    b = np.stack((s, s * event), 1)
    co = ANCHOR - np.flip(np.cumsum(np.flip(b, 1), 1), 1)
    cc = co + b
    pre = np.stack((co, np.maximum(co, cc), np.minimum(co, cc), cc), -1)
    x = bars(a, e, sign, stress)
    ensure((pre[:, -1, 3] == x[:, 0, 0]).all(), "seam")
    truth = np.sign((pre[:, :, 3] - pre[:, :, 0]).prod(1))
    return x, truth, g


def price_input(x):
    o, h, low, c = x.transpose(2, 0, 1)
    ensure((o[:, 0] == ANCHOR).all() and (o[:, 1:] == c[:, :-1]).all(), "input")
    v = np.stack(
        (o - ANCHOR, c - ANCHOR, h - np.maximum(o, c) - 1, np.minimum(o, c) - low - 1),
        2,
    )
    return torch.tensor(v, dtype=torch.float32) / D


def recover(h):
    o, c, u, d = (h.detach().numpy() * D).transpose(2, 0, 1)
    return np.stack((o, np.maximum(o, c) + u + 1, np.minimum(o, c) - d - 1, c), 2)


class Writer(nn.Module):
    def __init__(self, arm):
        super().__init__()
        ensure(arm in ARMS, "arm")
        self.arm = arm
        self.rotation = nn.Parameter(0.2 * torch.randn(4, 4))
        self.query = nn.Linear(2, H, bias=False)
        self.value = nn.Linear(2, H, bias=False)
        self.finish = nn.Linear(H, 2, bias=False)
        self.position = nn.Parameter(0.25 * torch.randn(H, T, T))

    def change(self, a):
        q = self.query(a).tanh().transpose(1, 2)
        v = self.value(a).tanh().transpose(1, 2)
        score = self.position.unsqueeze(0)
        if self.arm in ("both", "content", "unlinked"):
            score = score + q.unsqueeze(-1) * v.unsqueeze(-2)
        history = (score.softmax(-1) @ v.unsqueeze(-1)).squeeze(-1)
        m = (q + history) * 0.5 if self.arm in ("sum", "content") else q * history
        return self.finish(m.transpose(1, 2))

    def rotate(self):
        return torch.matrix_exp(self.rotation - self.rotation.T)

    def forward(self, x):
        r = self.rotate()
        a, b = (x @ r).chunk(2, dim=-1)
        return (torch.cat((a, b + self.change(a)), -1) @ r.T).flatten(1)

    def decode(self, z):
        r = self.rotate()
        a, b = (z.reshape(-1, T, 4) @ r).chunk(2, dim=-1)
        return torch.cat((a, b - self.change(a)), -1) @ r.T


def logit(z):
    return (z[::2] * z[1::2]).sum(-1) / (T * 4) ** 0.5


def price_cost(z, y):
    return nn.functional.softplus(-y[::2] * y[1::2] * logit(z)) / np.log(2)


def bits(z, y):
    return price_cost(z, y).mean()


def export(m):
    return {
        k: v.detach().numpy().astype("<f4").tobytes().hex()
        for k, v in m.named_parameters()
    }


def fingerprint(m):
    return hashlib.sha256(bytes.fromhex("".join(export(m).values()))).hexdigest()


def reload(arm, weights):
    m = Writer(arm)
    with torch.no_grad():
        for k, p in m.named_parameters():
            val = np.frombuffer(bytes.fromhex(weights[k]), dtype="<f4").copy()
            p.copy_(torch.tensor(val).reshape_as(p))
    ensure(export(m) == weights, "reload")
    return m.eval()


def fit(seed, rel):
    models = {}
    opts = {}
    for k in ARMS:
        torch.manual_seed(seed)
        models[k] = Writer(k)
        opts[k] = torch.optim.AdamW(
            models[k].parameters(), lr=0.02, weight_decay=0.001, foreach=False
        )
    ensure(len({fingerprint(v) for v in models.values()}) == 1, "initial")
    rng = np.random.default_rng(seed + 3300)
    shuffler = np.random.default_rng(seed + 6600)
    x0, y0, _ = quotes(np.random.default_rng(seed + 9900), 1024)
    a0 = price_input(x0)
    y0 = torch.tensor(y0)
    exposure = hashlib.sha256()
    log = []
    start = fingerprint(models["both"])
    for i in range(N + 1):
        if i in (0, 64, 160, 320, N):
            with torch.no_grad():
                rec = {k: float(bits(m(a0), y0)) for k, m in models.items()}
            print(seed, i, {k: round(v, 4) for k, v in rec.items()}, flush=True)
            log.append(dict(step=i, cost=rec))
        if i == N:
            break
        x, y, _ = quotes(rng, BATCH)
        exposure.update(x.tobytes() + y.tobytes())
        a = price_input(x)
        truth = torch.tensor(y)
        control = torch.tensor(shuffler.permutation(y))
        for k, m in models.items():
            opt = opts[k]
            opt.zero_grad(set_to_none=True)
            val = bits(m(a), control if k == "unlinked" else truth)
            ensure(torch.isfinite(val).item(), "nonfinite loss")
            val.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return dict(
        release=rel,
        seed=seed,
        initial=start,
        exposure=exposure.hexdigest(),
        parameters=sum(p.numel() for p in models["both"].parameters()),
        curve=log,
        final={k: export(m) for k, m in models.items()},
    )


if __name__ == "__main__":
    rel = init()
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=False)
    files = {}
    for s in SEEDS:
        p = folder / (str(s) + ".json")
        save(p, fit(s, rel))
        files[p.name] = sha(p)
    save(folder / "manifest.json", dict(files=files, release=rel))
