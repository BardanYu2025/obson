"""All inputs here are synthetic. Truth interventions are downstream diagnostics only."""

import torch
import torch.nn.functional as F
from .net import label, features, unit, legal
from .identity import CFG
from .measure import run, avg, price
from .series import candles, events, crosses


def mirror(x):
    return -x[..., [0, 2, 1, 3]]


def paired(q, arm):
    if arm in ("J", "P"):
        return q
    assert len(q) % 2 == 0 and arm in ("M", "D")
    a = q[: len(q) // 2]
    return torch.cat([a, mirror(a) if arm == "M" else a])


def local_rows(m, x):
    a = m.lift(features(x / unit(x)[:, None, None]))
    return a + m.gates[0] * m.row(a)


def select_heads(m):
    # Fix heads on separate short scenes, without inspecting long outputs.
    g = torch.Generator().manual_seed(CFG["select_seed"])
    x = events(g, 512, 16)
    top = m.key(local_rows(m, x)[:, :-1]).argmax(1)
    idx = torch.stack([x[:, :-1, 1].argmax(1), x[:, :-1, 2].argmin(1)], 1)
    hit = (top[:, :, None] == idx[:, None, :]).float().mean(0)
    return hit.argmax(0).tolist(), hit.tolist()


def trace(m, x, z, out, side, head, truth):
    """Intervene on one selected softmax in a frozen model, holding everything else fixed."""
    p = local_rows(m, x)
    mid = p[:, :-1]
    val = m.value(torch.cat([F.pad(mid[:, :-1], (0, 0, 1, 0)), mid, p[:, 1:]], -1))
    weights = m.key(mid).softmax(1)
    r = torch.arange(len(x))
    i = (x[:, :-1, 1 + side] * (1 - 2 * side)).argmax(1)
    w = weights[:, :, head]
    lin = (m.ask.weight @ m.v.weight @ m.merge.weight)[side]
    scalar = (val * lin).reshape(len(x), len(mid[0]), m.h, -1).sum(3)
    s = z[:, 2]
    contribution = ((weights - 1 / len(mid[0])) * scalar).sum(1) * s[:, None]
    raw = m.context(p)[:, 0] @ (m.ask.weight @ m.v.weight)[side]
    torch.testing.assert_close(raw * s, contribution.sum(1), atol=2e-5, rtol=1e-5)
    v = scalar[:, :, head]
    delta = (v[r, i] - (w * v).sum(1)) * s
    forced = out + delta
    return dict(
        top=avg(w.argmax(1) == i),
        mass=avg(w[r, i]),
        gap_to_top=avg(w.amax(1) - w[r, i]),
        signed_effect_by_head=(contribution / truth[:, None]).double().mean(0).tolist(),
        forced_error=avg((forced / truth - 1).abs()),
        forced_gain=avg(forced / truth),
        forced_four=int(((forced / truth > 0).reshape(-1, 4)).all(1).sum()),
    )


def stats(out, truth):
    ratio = (out / truth).reshape(-1, 4)
    ok = (ratio > 0).all(1)
    return dict(
        error=avg((ratio - 1).abs()),
        signed_gain=avg(ratio),
        all_four=int(ok.sum()),
        precise=int(((ratio - 1).abs() < 0.5).all(1).sum()),
        signed_by_group=ratio.double().mean(1).tolist(),
        success=ok.int().tolist(),
    )


def questions(m, n, heads):
    # Use new parents independent of the published crossing panel.
    # Random backgrounds for both directions come from exactly the same draw.
    x = events(
        torch.Generator().manual_seed(CFG["symmetry_seed"] + n), 4 * CFG["examples"], n
    )
    p = []
    ordinary = []
    for side, u in enumerate((x, mirror(x))):
        z, _ = run(m, u, False)
        pred = m.predict(z) * z[:, 2:3]
        t = label(u)
        ordinary.append(((pred - t).abs().mean(0) / t.abs().mean(0)).tolist())
        p.append(pred[:, side])
    out = {
        "ordinary": ordinary,
        "ordinary_defect": avg((p[0] + p[1]).abs()) / avg(label(x)[:, 0].abs()),
    }
    # Use fresh cross_seed via explicit input to independent constructor.
    v = fresh_cross(n)
    a = label(v)[:, 0]
    pred = []
    good = []
    for side, (name, q) in enumerate((("high", v), ("low", mirror(v)))):
        z, y = run(m, q)
        t = label(q)[:, side]
        assert torch.equal(t, a * (1 - 2 * side))
        assert torch.equal(z[:, 2].reshape(-1, 4), z[::4, 2:3].expand(-1, 4))
        p = m.predict(z)[:, side] * z[:, 2]
        row = dict(direct=stats(p, t), decoded=stats(label(y)[:, side], t))
        if heads is not None:
            row["mechanism"] = trace(m, q, z, p, side, heads[side], t)
        out[name] = row
        pred.append(p)
        good.append(torch.tensor(row["direct"]["success"], dtype=torch.bool))
    out.update(
        defect=avg(((pred[0] + pred[1]) / a).abs()),
        both=int((good[0] & good[1]).sum()),
        high_only=int((good[0] & ~good[1]).sum()),
        low_only=int((good[1] & ~good[0]).sum()),
    )
    return out


def fresh_cross(n):
    x = crosses(n, seed=CFG["symmetry_seed"] + 10000)
    t = label(x)[:, 0].reshape(-1, 4)
    assert (
        torch.equal(t, t[:, :1] * t.new_tensor([[1, -1, -1, 1]]))
        and (t[:, 0] > 0).all()
    )
    return x


def regroup(x):
    """Sort the same local bodies and wicks, suppress gaps on both sides."""
    d = x - x[:, :, :1]
    # Sort in each 128 block, producing sustained excursions without changing net returns.
    order = (
        d[:, :, 3].reshape(len(x), 4, 128).argsort(dim=2, stable=True, descending=True)
    )
    order = (order + 128 * torch.arange(4)[None, :, None]).flatten(1)
    e = d.gather(1, order[:, :, None].expand_as(d))

    def join(q):
        return q + F.pad(q[:, :-1, 3].cumsum(1), (1, 0))[:, :, None]

    a, b = join(d), join(e)
    assert torch.equal(unit(a), unit(b)) and torch.equal(
        a[:, 127::128, 3], b[:, 127::128, 3]
    )
    return a, b


def geometry(x):
    s = unit(x)
    excursion = x.abs().flatten(1).amax(1) / s
    return torch.quantile(excursion, torch.tensor([0.50, 0.95, 0.99])).tolist()


def reconstruct(m, x, tick):
    """Predict only historical prices, aligned to the parent log-price coordinate."""
    origin = x[:, :1, :1]
    rel = x - origin
    z, y = run(m, rel)
    assert torch.equal(rel, legal(rel))
    assert torch.equal(unit(rel), unit(mirror(rel)))
    return (y + origin) / tick[:, :, None], z, rel


def score_path(m, x, tick):
    y, z, rel = reconstruct(m, x, tick)
    ym, zm, _ = reconstruct(m, mirror(x), tick)
    price_metrics = []
    reads = []
    for seq, pred, a in ((x, y, z), (mirror(x), ym, zm)):
        u = seq / tick[:, :, None]
        price_metrics.append(price(u, pred, torch.ones_like(tick)))
        truth = label(u)
        idx = torch.stack([u[:, :-1, 1].argmax(1), u[:, :-1, 2].argmin(1)], 1)
        raw = u[:, :, 3].gather(1, idx)
        direct = m.predict(a) * a[:, 2:3] / tick + u[:, 0, :1]
        reads.append(
            {
                key: (v - truth).abs().mean(0).tolist()
                for key, v in (
                    ("direct", direct),
                    ("decoded", label(pred)),
                    ("same_bar", raw),
                )
            }
        )
    hits = (y - x / tick[:, :, None]).abs().amax(2) < 0.5
    hitsm = (ym - mirror(x) / tick[:, :, None]).abs().amax(2) < 0.5
    return dict(
        excursion=geometry(rel),
        price=price_metrics,
        readout=reads,
        mirror_drift_ticks=avg((y - mirror(ym)).abs()),
        both=avg(hits & hitsm),
        both_interior=avg((hits & hitsm)[:, 1:]),
        both_first=avg((hits & hitsm)[:, 0]),
        endpoint_bias_ticks=avg(y[:, -1, 3] - x[:, -1, 3] / tick[:, 0]),
    )


def overlap(x, y, v, tick, step):
    # Compare the same market timestamp after restoring both opening offsets.
    common = x[:, step:512] / tick[:, :, None]
    a = y[:, step:]
    b = v[:, : 512 - step]
    old = (a - common).abs().amax(2) < 0.5
    new = (b - common).abs().amax(2) < 0.5
    shift = (b - a).abs().amax(2)

    def group(g):
        prior, current = old[:, g], new[:, g]
        return dict(
            count=prior.numel(),
            both=avg(prior & current),
            lost=int((prior & ~current).sum()),
            gained=int((current & ~prior).sum()),
            neither=int((~prior & ~current).sum()),
            drift=avg(shift[:, g]),
            drift_half=avg(shift[:, g] >= 0.5),
            p99=torch.quantile(shift[:, g].flatten(), 0.99).item(),
        )

    return dict(
        all=group(slice(None)),
        first=group(slice(0, 1)),
        interior=group(slice(1, None)),
        losses_by_parent=(old & ~new).sum(1).tolist(),
    )


def first_columns(z):
    return F.pad(z[:, 3:8].double(), (0, 1), value=1.0)


def first_fit(m):
    # 18 coefficients only, shared over mirrors and all test displacements.
    a, _ = candles(torch.Generator().manual_seed(823551), 256, 512)
    z, _ = run(m, a, False)
    design = first_columns(z)
    y = a[:, 0, 1:].double() / z[:, 2:3].double()
    return torch.linalg.lstsq(design, y, driver="gelsd").solution


def first_check(z, coef, target, tick, original):
    estimate = (first_columns(z) @ coef) * z[:, 2:3].double()
    quote = legal(F.pad(estimate, (1, 0)))
    err = ((quote - target[:, 0].double()) / tick).abs()
    baseline = (original[:, 0] - target[:, 0] / tick).abs()
    before = baseline.amax(1) < 0.5
    after = err.amax(1) < 0.5
    return dict(
        before=int(before.sum()),
        after=int(after.sum()),
        fixed=int((~before & after).sum()),
        lost=int((before & ~after).sum()),
        original_mae=avg(baseline[:, 1:]),
        probe_mae=avg(err[:, 1:]),
    )


def sliding(m, x, tick, coef=None):
    y, _, _ = reconstruct(m, x[:, :512], tick)
    result = {}
    for step in (1, 64):
        v, z, target = reconstruct(m, x[:, step : step + 512], tick)
        result[str(step)] = overlap(x, y, v, tick, step)
        if coef is not None:
            result[str(step)]["probe"] = first_check(
                z, coef, target, tick, v - x[:, step : step + 1, :1] / tick[:, :, None]
            )
    return result


@torch.no_grad()
def diagnose(m):
    heads, calib = (None, None) if m.arm == "P" else select_heads(m)
    x, tick = candles(
        torch.Generator().manual_seed(CFG["roll_seed"]), CFG["examples"], 576
    )
    a, b = regroup(x[:, :512])
    coef = first_fit(m)
    return dict(
        heads=heads,
        head_hits=calib,
        problem={str(n): questions(m, n, heads) for n in (16, 512)},
        first_coef=coef.tolist(),
        roll=[sliding(m, v, tick, coef) for v in (x, mirror(x))],
        paths={
            k: score_path(m, w, tick)
            for k, w in (("walk", x[:, :512]), ("unordered", a), ("ordered", b))
        },
    )
