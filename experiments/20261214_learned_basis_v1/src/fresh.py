"""No marker, no periodic grid. Tests on unseen synthetic streams, never used for training."""

import numpy as np
import torch
from torch.nn import functional as F
from .signals import candles, make, crop, normalize
from .judge import probe, hit


def fresh_pairs(cfg, j):
    n = cfg["phase_pairs"]
    key = cfg["questions"][j]
    rng = np.random.default_rng([cfg["fresh"], j])
    # Two possible continuations that contain exactly the same multiset of OHLC rows.
    c = rng.normal(size=(n, 520)).cumsum(1).astype("f")
    rows = np.repeat(c[:, None, :], 2, axis=1)
    start = rng.integers(12, 430, n)
    for i, a in enumerate(start):
        pos = a + rng.integers(16, 35)
        anchor = c[i, pos - 1]
        up, down = rng.uniform(1.5, 4.0, 2) * rng.choice([-1, 1]) * np.array([1, -1])

        def wave(value, length):
            return [value] * length + [0]

        if key == "order":
            m, k = rng.integers(1, 5, 2)
            pos_run, neg_run = wave(up, m), wave(down, k)
            patterns = (pos_run + neg_run, neg_run + pos_run)
        elif key == "duration":
            m, k = rng.integers(2, 5), rng.integers(1, 5)
            patterns = (
                wave(up, m + 1) + wave(down, k) + wave(up, m - 1),
                wave(up, m) + wave(down, k) + wave(up, m),
            )
        else:
            assert key == "recurrence"
            b, d, e, f = [
                wave(v, k)
                for v, k in zip(
                    (up, up, down, down), rng.integers(1, 4, 4), strict=True
                )
            ]
            patterns = (b + d + e + f, b + e + d + f)
        end = pos + len(patterns[0])
        rows[i, :, pos:end] = anchor + np.array(patterns, dtype="f")
        rows[i, :, end:] += anchor - c[i, end - 1]
    x = torch.from_numpy(candles(rows.reshape(2 * n, 520)))
    a = torch.from_numpy(start).repeat_interleave(2)
    short = crop(x, a).numpy()
    order = np.lexsort(short.transpose(2, 0, 1), axis=-1)
    bag = np.take_along_axis(short, order[:, :, None], axis=1)
    if not np.array_equal(bag[::2], bag[1::2]) or not np.all(
        np.any(short[::2] != short[1::2], axis=(1, 2))
    ):
        raise ValueError("Pairs differ in counts or have no change")
    return x, a


def vote(y, target):
    y = y.reshape(-1, 2, 64)
    left = (y - target[:, :1]).square().mean(-1)
    right = (y - target[:, 1:]).square().mean(-1)
    lab = hit(right - left)
    return lab, (lab[:, 0] + 1 - lab[:, 1]) / 2


def turn(y):
    d = y.diff(dim=-1)
    # 1 for a strict peak, -1 for a strict trough. Flats are neither.
    return torch.where(d[..., :-1] * d[..., 1:] < 0, d[..., :-1].sign(), 0.0)


def detail(pred, truth):
    a, b = turn(pred), turn(truth)
    pred_n = int((a != 0).sum())
    true_n = int((b != 0).sum())
    good = int(((a == b) & (a != 0)).sum())
    close = (pred - truth).abs().mean(-1)
    delta = (pred.diff(dim=-1) - truth.diff(dim=-1)).abs().mean(-1)
    y = truth.diff(dim=-1)
    d = pred.diff(dim=-1)
    # Pooled magnitudes count all requested adjacent changes. Zero predicts a flat close.
    flat = y.abs().mean()
    return dict(
        flat_delta=flat.item(),
        relative_to_flat=(delta.mean() / flat.clamp_min(1e-12)).item(),
        motion_ratio=(d.abs().mean() / flat.clamp_min(1e-12)).item(),
        edge_cosine=float((d * y).sum() / (y.norm() * d.norm()).clamp_min(1e-12)),
        close_mae=close.mean().item(),
        delta_mae=delta.mean().item(),
        per_path_delta=delta.mean(0).tolist(),
        predicted=pred_n,
        actual=true_n,
        correct=good,
        missed=true_n - good,
        extra=pred_n - good,
        f1=2 * good / max(pred_n + true_n, 1),
        precision=good / max(pred_n, 1),
        recall=good / max(true_n, 1),
    )


@torch.no_grad()
def basis_report(net):
    enc = net.enc
    g = torch.Generator().manual_seed(49055)
    h = torch.randn(128, 512, 3, generator=g)
    v = torch.randn(32, 192, generator=g)

    def proj(x):
        return enc.decode_fields(enc.encode_fields(x))

    def energy(x):
        return F.normalize(x, dim=1)[:, 1:].square().sum(1).mean().item()

    p = proj(h)
    return dict(
        channel_energy=energy(enc.channel) if hasattr(enc, "channel") else 0.0,
        partner_energy=energy(enc.band * enc.allowed) if hasattr(enc, "band") else 0.0,
        shift_residual=float((p.roll(1, 1) - proj(h.roll(1, 1))).norm() / p.norm()),
        roundtrip_max=float((enc.encode_fields(enc.decode_fields(v)) - v).abs().max()),
    )


@torch.no_grad()
def fresh(net, cfg):
    read, _, _ = probe(net, cfg)
    n = cfg["phase_pairs"]
    out = dict(basis=basis_report(net))
    for j, key in enumerate(cfg["questions"]):
        x, start = fresh_pairs(cfg, j)
        s = normalize(crop(x, start))[0]
        target = s[:, :, 3].reshape(n, 2, 64)
        direct = vote(read(net.enc(s)), target)[1]
        labs, scores = [], []
        for k in range(9):
            p = normalize(x[:, k : k + 512])[0]
            q = net.query(net.enc(p), start - k)[0]
            lab, score = vote(read(q), target)
            labs.append(lab)
            scores.append(score)
        scores = torch.stack(scores[:8])
        changes = torch.stack(labs).diff(dim=0).abs().mean(-1)
        out[key] = dict(
            mean_accuracy=scores.mean().item(),
            mean_flip=changes.mean().item(),
            per_pair_accuracy=scores.mean(0).tolist(),
            per_pair_flip=changes.mean(0).tolist(),
            direct=direct.mean().item(),
            accuracy=scores.mean(1).tolist(),
        )
    raw, _ = make(cfg["detail"], 1, 3 * n, blocks=34)
    x = raw[:n]
    start = torch.from_numpy(np.random.default_rng(cfg["detail"]).integers(16, 431, n))
    s = normalize(crop(x, start))[0]
    truth = s[:, :, 3]
    direct = read(net.enc(s))
    out["direct64"] = detail(direct[None], truth[None])
    predictions = []
    for k in range(8):
        p = normalize(x[:, k : k + 512])[0]
        z = net.enc(p)
        if k == 0:
            whole = net.ohlc["512"](z).reshape(n, 512, 4)
            out["whole512"] = dict(
                ohlc_mae=(whole - p[:, :, :4]).abs().mean((0, 1)).tolist(),
                **detail(whole[None, :, :, 3], p[None, :, :, 3]),
            )
        predictions.append(read(net.query(z, start - k)[0]))
    out["detail"] = detail(torch.stack(predictions), truth[None].expand(8, -1, -1))
    return out
