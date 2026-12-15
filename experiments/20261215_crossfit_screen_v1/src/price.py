"""Price, overlap, ordinary process questions and the use of code levels."""

import torch
from .candles import batch, C, inputs
from .training import generator, reads, shape, predict, overlap
from .model import store, pack, unpack


def metrics(p, q):
    err = (p - q).abs()
    _, body, up, low = shape(p)
    _, b, u, lower = shape(q)
    r = dict(ohlc=err.mean().item(), body=(body - b).abs().mean().item())
    for name, sl in [
        ("near", slice(448, 512)),
        ("mid", slice(256, 448)),
        ("far", slice(0, 256)),
    ]:
        x = err[:, sl]
        for f, v in zip("ohlc", x.mean((0, 1)), strict=True):
            r[name + "_" + f] = v.item()
        r[name + "_p90"] = torch.quantile(x, 0.9).item()
        r[name + "_upper"] = (up - u).abs()[:, sl].mean().item()
        r[name + "_lower"] = (low - lower).abs()[:, sl].mean().item()
        d = (p[:, :, 3] - q[:, :, 3]).diff(dim=1).abs()
        r[name + "_change"] = d[:, max(1, sl.start) - 1 : sl.stop - 1].mean().item()

    def turn(x):
        d = x[:, :, 3].diff(dim=1)
        a, b = d[:, :-1], d[:, 1:]
        return (
            (a > 0.5) & (b < -0.5),
            (a < -0.5) & (b > 0.5),
            (a.abs() <= 0.5) & (b.abs() <= 0.5),
        )

    peak, trough, _ = turn(p)
    h, lower, flat = turn(q)
    for k, t, v in [("peak", h, peak), ("trough", lower, trough)]:
        r[k + "_precision"] = float((v & t).sum() / v.sum().clamp_min(1))
        r[k + "_recall"] = float((v & t).sum() / t.sum().clamp_min(1))
        r[k + "_count"] = int(v.sum())
    r["false"] = float(((peak | trough) & flat).sum() / flat.sum().clamp_min(1))
    return r


def entropy(x):
    v = x.unique(return_counts=True)[1] / x.numel()
    return float(-v @ v.log2())


def evaluate(m, s):
    g = generator(C["price_seed"])
    bank = {k: [] for k in ["truth", *C["stores"]]}
    ys = []
    data = {k: [] for k in C["stores"]}
    codes = []
    cards = []
    for i in range((C["bank"] + C["price_n"]) // C["batch"]):
        b = batch(g, i)
        u = m.writer(inputs(b["now"]), s["level"])
        bank["truth"].append((b["truth"] - s["mean"]) / s["std"])
        test = i * C["batch"] >= C["bank"]
        if test:
            ys.append(b["now"])
            codes.append(u)
            prev, blind = m.writer(
                torch.cat([inputs(b["old"]), b["masked"]]), s["level"]
            ).chunk(2)
            cards.append(b["sign"])
        for k in C["stores"]:
            z = store(u, k)
            bank[k].append(reads(z, b["tests"]))
            if not test:
                continue
            pred = m.price(z, s["level"])
            first = m.price(store(prev, k), s["level"])
            delta = (
                m.delta((z - store(prev, k)).transpose(1, 2)).transpose(1, 2)
                * s["delta"]
            )
            diff = (delta - (b["now"] - b["old"])).abs().flatten(1)[:, 1:]
            data[k].append(
                (
                    pred,
                    overlap(first, pred, b["offset"]).abs(),
                    diff,
                    m.margin(store(blind, k), b),
                )
            )
    u = torch.cat(codes)
    wire = pack(u)
    if wire.shape != (C["price_n"], 512) or not torch.equal(
        unpack(wire), store(u, "byte")
    ):
        raise ValueError("pack")
    y = torch.cat(ys)
    out = dict(
        entropy=entropy(wire),
        codes=wire.unique().numel(),
        saturated=float((u.abs() > 0.99).float().mean()),
        channel_entropy=[entropy(x) for x in unpack(wire).unbind(-1)],
        quant_error=float((unpack(wire) - u).abs().mean()),
    )

    def split(k):
        t = torch.cat(bank[k]).double()
        return t[: C["bank"]].flatten(0, 1), t[C["bank"] :].flatten(0, 1)

    tr, te = split("truth")
    for k in C["stores"]:
        p, sliding, diff, margin = [torch.cat(v) for v in zip(*data[k], strict=True)]
        x, v = split(k)
        mse = (predict(x, tr, v) - te).square().mean(0)
        out[k] = dict(
            price=metrics(p, y),
            overlap=float(sliding.mean()),
            delta=float(diff.mean()),
            facts=mse.tolist(),
            fact_mean=float(mse.mean()),
            paired=float((0.5 + 0.5 * margin.sign() * torch.cat(cards)).mean()),
        )
    return out
