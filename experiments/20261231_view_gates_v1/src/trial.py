"""Synthetic-only paired screen. This entry point has no market-data input."""

from copy import deepcopy
from itertools import permutations
from pathlib import Path
import math
import sys
import numpy as np
import torch
import torch.nn.functional as F
from model import Model, N, relative
from base import ROOT, sha, save, ensure

B = 24
STEPS = 384
# The six balanced four-move patterns are used only to evaluate transfer.
WORDS = np.array(sorted(set(permutations([-1, -1, 1, 1]))))
ARMS = {
    "price": ("plain", "off"),
    "content_price": ("content", "off"),
    "scale_price": ("scale", "off"),
    "plain": ("plain", "on"),
    "content": ("content", "on"),
    "scale": ("scale", "on"),
    "wrong": ("content", "wrong"),
    "scale_wrong": ("scale", "wrong"),
}


def draw(r, words, zoom):
    # Open and close depend on the same path. No shared noise between examples.
    base = np.repeat(words, 4, axis=1)
    steps = base * r.uniform(0.55, 1.45, base.shape) + r.normal(0, 0.98, base.shape)
    # Bridge each half separately. Equal final level is not a class signal.
    a = steps.reshape(-1, 2, N // 2)
    a -= a.mean(-1, keepdims=True)
    close = steps.cumsum(-1)
    op = np.column_stack([np.zeros(len(close)), close[:, :-1]]) + r.normal(
        0, 0.15, base.shape
    )
    hi = np.maximum(op, close) + r.exponential(0.55, base.shape)
    lo = np.minimum(op, close) - r.exponential(0.55, base.shape)
    log = np.stack([op, hi, lo, close], axis=2)
    anchor = r.uniform(100, 2000, (len(log), 1, 1))
    return torch.from_numpy(anchor * np.exp(zoom[:, None, None] * log / 1e4))


def redraw(q, k, r):
    n = len(q)
    u = r.integers(k, size=(n, N // k))
    v = (u + r.integers(1, k, size=u.shape)) % k

    def view(j):
        idx = torch.from_numpy(j + np.arange(0, N, k))
        return q[torch.arange(n)[:, None], idx].repeat_interleave(k, 1)

    return view(u), view(v)


def batches(seed, count):
    r = np.random.default_rng(seed)
    for step in range(count):
        # Unrestricted random signs during training. No templates supplied.
        q = draw(r, r.choice([-1, 1], size=(B, 8)), 4.0 ** r.uniform(-1, 1, B))
        yield torch.cat([q, *redraw(q, 2 if step % 2 == 0 else 4, r)])


def questions(n):
    r = np.random.default_rng(81273)
    a = r.integers(6, size=n)
    b = (a + r.integers(1, 6, size=n)) % 6
    suffix = r.integers(6, size=n)

    def pattern(w):
        return np.column_stack([WORDS[w], WORDS[suffix]])

    left, right = pattern(a), pattern(b)
    # Four queries. A,B with new independent draws of each. Half of zoom
    # assignments agree and half actively mislead. Repeat on the SAME quotes.
    words = np.concatenate([left, right, left, right, left, right])
    quotes = draw(r, words, np.ones(len(words)))
    sign = r.choice([-1, 1], n)
    levels = np.concatenate([sign, -sign, -sign, sign, sign, -sign])
    zoom = 4.0**levels
    hard = np.maximum((np.diff(left) != 0).sum(1), (np.diff(right) != 0).sum(1)) >= 5
    return quotes, resize(quotes, zoom), hard


def resize(q, zoom):
    return (
        q[:, :1, :1]
        * (q / q[:, :1, :1]) ** torch.as_tensor(zoom, dtype=q.dtype)[:, None, None]
    )


def similarity(c, wrong):
    u, v, w = F.normalize(c, dim=1).chunk(3)
    if wrong:
        v, w = v.roll(1, 0), w.roll(1, 0)
    within = 1 - ((u * v + u * w + v * w).sum(1) / 3).mean()
    g = u @ u.T
    cross = g[~torch.eye(len(g), dtype=torch.bool)].square().mean()
    return within, cross


def live(net, q, mode):
    x, valid, _, s = relative(q, torch.full((len(q),), N))
    m = net.joint.matrices()
    c = net.joint.pack(net.hidden(x, valid, mode, s), m)
    return c, x, valid, m


def losses(net, q, mode, task):
    c, x, valid, m = live(net, q, mode)
    e = net.decode(c[:B], m, valid[:B]) - x[:B]
    p = (e.abs().sum() + (e[:, :, 1:] - e[:, :, :1]).abs().sum()) / (B * (7 * N - 1))
    pull, h = similarity(c, task == "wrong")
    return p, pull, h


def stats(c, hard):
    # All candidates appear in every question. A fixed candidate gives zero switch.
    a, b, x, y, z, t = F.normalize(c.double(), dim=1).chunk(6)
    m = torch.stack([((a - b) * v).sum(1) for v in [x, -y, z, -t]], 1)
    hit = m > 1e-10
    change = hit[:, 0] & hit[:, 1]
    stay = ((hit[:, 0] & hit[:, 2]).double() + (hit[:, 1] & hit[:, 3]).double()) * 0.5
    return dict(
        single=hit.double().mean().item(),
        switch=change.double().mean().item(),
        agree_switch=(hit[:, 2] & hit[:, 3]).double().mean().item(),
        complex_switch=change[hard].double().mean().item(),
        keep=stay.mean().item(),
        all=hit.all(1).double().mean().item(),
        gap=m.mean().item(),
        matched=torch.stack(
            [(a * x).sum(1), (b * y).sum(1), (a * z).sum(1), (b * t).sum(1)]
        )
        .mean()
        .item(),
        unmatched=torch.stack(
            [(a * y).sum(1), (b * x).sum(1), (a * t).sum(1), (b * z).sum(1)]
        )
        .mean()
        .item(),
        switch_bits=np.packbits(change.numpy()).tobytes().hex(),
        ties=(m.abs() <= 1e-10).sum().item(),
    )


def price_stats(e):
    v = e.abs()
    return dict(
        mae=v.mean().item(),
        p99=torch.quantile(v, 0.99).item(),
        wick=v[:, :, [1, 2]].mean().item(),
        early=v[:, :8].mean().item(),
        late=v[:, -8:].mean().item(),
    )


@torch.no_grad()
def evaluate(net, mode, quiz):
    q, zoomed, hard = quiz

    def read(q):
        codes, errs = [], []
        for z in q.split(128):
            c, x, valid, m = live(net, z, mode)
            codes.append(c)
            errs.append(net.decode(c, m, valid) - x)
        return torch.cat(codes), torch.cat(errs)

    c, e = read(zoomed)
    orig, _ = read(q)
    within = []
    cross = []
    for panel in batches(628, 12):
        u, _, _, _ = live(net, panel, mode)
        a, b = similarity(u, False)
        within.append(a.item())
        cross.append(b.item())
    # A control that hides the price scale from the learned gate at inference.
    bypass = None
    if mode == "scale":
        bypass = torch.cat([live(net, z, "content")[0] for z in zoomed.split(128)])
    return dict(
        bypass=stats(bypass, hard) if bypass is not None else None,
        price=price_stats(e),
        zoom=stats(c, hard),
        unit=stats(orig, hard),
        zoom_change=(1 - F.cosine_similarity(c.double(), orig.double())).mean().item(),
        within=np.mean(within),
        cross=np.mean(cross),
        rel=np.mean(within) + np.mean(cross),
    )


def train(net, mode, task, stream, count, lr, weight, quiz=None):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, foreach=False)
    curve = {}
    for step, q in enumerate(stream, 1):
        opt.param_groups[0]["lr"] = lr * (
            0.55 + 0.45 * math.cos(math.pi * step / count)
        )
        opt.zero_grad(set_to_none=True)
        p, pull, h = losses(net, q, mode, task)
        (p + (weight if task != "off" else 0.0) * (pull + h)).backward()
        for group in net.groups():
            torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)
        opt.step()
        if quiz is not None and step in (96, count):
            curve[str(step)] = evaluate(net, mode, quiz)
    return curve


def fixed_weight(net):
    ratios = []
    cos = []
    shared = [
        p
        for n, p in net.named_parameters()
        if n.startswith(("encoder.", "joint.", "start.", "end"))
        and not n.endswith("router")
    ]
    for q in batches(1788, 8):
        p, pull, h = losses(net, q, "plain", "on")

        def grad(loss):
            return torch.cat(
                [
                    x.flatten()
                    for x in torch.autograd.grad(loss, shared, retain_graph=True)
                ]
            )

        gp, gr = grad(p), grad(pull + h)
        ratios.append((gp.norm() / gr.norm()).item())
        cos.append(F.cosine_similarity(gp, gr, dim=0).item())
    return dict(weight=float(0.25 * np.median(ratios)), cos=cos)


def controls(quiz):
    q, zoomed, hard = quiz
    x, _, _, s = relative(zoomed, torch.full((len(q),), N))
    t = x[..., 3]
    return dict(
        price=stats(x.flatten(1), hard),
        close=stats(t, hard),
        increments=stats(t.diff(dim=1), hard),
        coarse=stats(t[:, 3::4].diff(dim=1, prepend=t[:, :1] * 0), hard),
        scale=stats(torch.stack([s.log(), torch.ones_like(s)], 1), hard),
        complex=int(hard.sum()),
    )


def main(seed, path):
    ensure(seed in (873, 874), "seed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    quiz = questions(1024)
    start = Model()
    result = dict(
        seed=seed,
        release=sha(ROOT / "release.json"),
        controls=controls(quiz),
        parameters=sum(p.numel() for p in start.parameters()),
        initial=evaluate(start, "plain", quiz),
    )
    train(start, "plain", "off", batches(77791, 768), 768, 0.001, 0)
    result["parent"] = evaluate(start, "plain", quiz)
    result["calibration"] = fixed_weight(start)
    result["arms"] = {}
    for name, (mode, task) in ARMS.items():
        net = deepcopy(start)
        result["arms"][name] = train(
            net,
            mode,
            task,
            batches(97700, STEPS),
            STEPS,
            0.0003,
            result["calibration"]["weight"],
            quiz,
        )
        print(seed, name, "complete", flush=True)
    save(path, result)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
