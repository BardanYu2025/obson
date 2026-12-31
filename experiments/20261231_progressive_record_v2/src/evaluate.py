"""Only generated histories. Times, families and answers never enter the network."""

import torch
from torch.nn import functional as F
from paths import raw
from progressive import pca, quantize, span, close, WIDTHS, unpack, pack
from base import ensure


def paired(n, seed):
    # Fixed two keys. Swap two complete, closed excursions. Last 16 bars unchanged.
    # A second query rescales one of the excursions without changing its order.
    g = torch.Generator().manual_seed(seed)

    def sample(*s):
        return torch.randn(*s, dtype=torch.double, generator=g)

    delta = sample(n, 4, 8)

    def view():
        d = delta + 0.65 * sample(n, 4, 8)
        c = (d - d.mean(-1, keepdim=True)).cumsum(-1)
        c[..., -1] = 0.0
        o = F.pad(c[..., :-1], (1, 0))
        return torch.stack(
            (
                o,
                torch.maximum(o, c) + 0.3 * sample(n, 4, 8).abs(),
                torch.minimum(o, c) - 0.3 * sample(n, 4, 8).abs(),
                c,
            ),
            -1,
        )

    left, right = view(), view()
    amp = torch.tensor([1.5, 0.7, 1.0, 1.0], dtype=left.dtype)[None, :, None, None]

    def group(x):
        return torch.stack([x, x[:, [1, 0, 2, 3]]], 1)

    paths = torch.cat((group(left), group(right), group(right * amp)), 1)
    q = 10000 * (paths.flatten(2, 3) / 10000).exp()
    return raw(q.flatten(0, 1)).reshape(n, 6, 32, 4)


def change(v):
    z = F.normalize(v.double().reshape(-1, 6, v.shape[-1]), dim=-1)
    scores = z[:, 2:] @ z[:, :2].transpose(1, 2)
    margin = (scores[..., 0] - scores[..., 1]) * torch.tensor([1, -1, 1, -1])
    success = (margin > 0).float()
    return dict(
        switch=float(success[:, :2].prod(1).mean()),
        keep=float((success[:, :2] * success[:, 2:]).mean()),
        four=float(success.prod(1).mean()),
        individual=float(success.mean()),
        ties=float((margin == 0).float().mean()),
        both_cases=success.prod(1).byte().tolist(),
    )


def dpcm(x):
    # 2 bits/close: quantize innovations relative to the accumulated reconstruction.
    levels = torch.tensor([-0.8, -0.2, 0.2, 0.8])
    last = torch.zeros_like(x[:, 0])
    frames = []
    for v in x.unbind(1):
        last = last + levels[torch.bucketize(v - last, torch.tensor([-0.5, 0.0, 0.5]))]
        frames.append(last)
    return torch.stack(frames, 1)


def simple(bank, x):
    mu, q, s = pca(bank[..., 3], 32)
    step = 0.4 * s
    _, v = quantize((x[..., 3] - mu) @ q, step)
    out = {str(k): mu + v[:, :k] @ q[:, :k].T for k in WIDTHS}
    out["feedback"] = dpcm(x[..., 3])
    return out


def measure(truth, full, rough):
    # All measures include every pair of distinct closes once, no price threshold tuning.
    # Cast before any subtraction. A tie is never a guarantee.
    truth, full, rough = truth.double(), full.double(), rough.double()
    err = rough - truth
    eps = (full - truth).abs().amax(1)
    rho = span(rough - full)
    bound = rho + 2 * eps
    i, j = torch.triu_indices(32, 32, offset=1)
    delta = truth[:, j] - truth[:, i]
    shown = rough[:, j] - rough[:, i]
    ok = delta.abs() > bound[:, None]
    ensure((~ok | ((delta * shown) > 0)).all(), "invalid certificate")
    rate = ok.float().mean(-1)
    return dict(
        mae=float(err.abs().mean()),
        range_error=float(span(err).mean()),
        p95=float(span(err).quantile(0.95)),
        median_rho=float(rho.median()),
        coverage=float(rate.mean()),
        rates=rate.tolist(),
        by_lag=[
            float(ok[:, (j - i >= a) & (j - i <= b)].float().mean())
            for a, b in [(1, 4), (5, 16), (17, 31)]
        ],
        family=[float(rate[n::4].mean()) for n in range(4)],
        direction=float(
            ((delta * shown > 0) & (delta != 0)).sum() / (delta != 0).sum()
        ),
    )


@torch.no_grad()
def inspect(net, model, x, mats, quiz, display=False):
    y, z = net(x)
    a = x.flatten(1) if model.arm == "R" else z
    q, b, step = model.maps()
    enc, dec = model.full_maps((q, b, step))
    stored = ((a - model.mu).double() @ enc).float()
    restore = (model.mu.double() + stored.double() @ dec).float()
    full = restore.reshape_as(x) if model.arm == "R" else net.readback(restore, mats)
    target = x if model.arm == "R" else y
    error = float((full - target).abs().max())
    # The only input to a preview is a physical byte array. Never round a hidden suffix into it.
    ids = pack(quantize(stored[:, :32], step)[0])
    rough = {
        str(k): close(
            net,
            model.arm,
            model.preview(ids[:, : k // 2].contiguous().clone(), (q, b, step)),
            mats,
        )
        for k in WIDTHS
    }
    proof = {k: measure(x[..., 3], full[..., 3], v) for k, v in rough.items()}
    common = {k: measure(x[..., 3], x[..., 3], v)["coverage"] for k, v in rough.items()}
    for k in WIDTHS:
        one = close(
            net, model.arm, model.preview(ids[:1, : k // 2].clone(), (q, b, step)), mats
        )
        torch.testing.assert_close(one, rough[str(k)][:1], rtol=2.0e-5, atol=2.0e-5)
    # Remove exactly the revealed quantized component and leave its residual + all later bits.
    lost = stored.clone()
    lost[:, :16] -= (unpack(ids[:, :8]).float() - 7.5) * step[:16]
    residual = (model.mu.double() + lost.double() @ dec).float()
    without = close(net, model.arm, residual, mats)
    removed = measure(x[..., 3], full[..., 3], without)
    for value in (removed,):
        value.pop("rates")
    info = dict(
        common=common,
        proof=proof,
        omitted=removed,
        full_error=error,
        roundtrip=float((a - restore).abs().max()),
        price=float((full - x).abs().mean()),
        prior_price=float((target - x).abs().mean()),
        shape=list(stored.shape),
        dual_error=float((b @ q - torch.eye(32)).abs().max()),
        drift=float((enc @ dec - torch.eye(a.shape[1])).abs().max()),
        condition=float(torch.linalg.cond(enc)),
    )
    if display:
        info["examples"] = [
            dict(
                original=x[i, :, 3].tolist(),
                coarse={k: v[i].tolist() for k, v in rough.items()},
                full=full[i, :, 3].tolist(),
                precision_removed=without[i].tolist(),
                buffer=ids[i].tolist(),
            )
            for i in range(16)
        ]
        qa = quiz.flatten(0, 1)
        zq = (
            qa.flatten(1)
            if model.arm == "R"
            else torch.cat([net(u)[1] for u in qa.split(128)])
        )
        saved = ((zq - model.mu).double() @ enc).float()
        symbols = quantize(saved[:, :16], step[:16])[1]
        info["match"] = dict(
            full=change(saved),
            digits=change(symbols),
            before=change(zq),
            price=change(qa.flatten(1)),
            increments=change(qa.diff(dim=1).flatten(1)),
        )
    return info
