"""Matched artificial probes. Decisions are made per seed, never pooled."""

import torch
import torch.nn.functional as F
from .identity import CFG
from .price import avg, price
from .readout import quote, decode, rows
from .data import scenes, stream, candles
from .update import body, opposite, record


@torch.no_grad()
def encode(model, x):
    return torch.cat([model.encode(t) for t in x.split(CFG["evaluation_batch"])])


def summary(z, side=None):
    # Same affine reader applied to a full window or separately to two pieces.
    b = len(z)
    n = int(z[0, 0])
    h = F.pad(rows(z), (0, 0, 1, 0)).reshape(b, 2, n // 2, 8)
    if side is not None:
        h = h.chunk(2, 2)[side]
    # Drop the first pair of each query for consistent treatment of metadata.
    return F.pad(h[:, :, 1:].double().mean(2).flatten(1), (0, 1), value=1.0)


def group(pred, y):
    return (pred.sign() == y).reshape(-1, 4).all(1)


def compare(a, b):
    assert a.dim() == 1 and b.shape == a.shape
    g = stream(CFG["resample_seed"])
    ids = torch.randint(len(a), (CFG["resamples"], len(a)), generator=g)
    diff = a.double() - b.double()
    means = diff[ids].mean(1)
    ci = means.quantile(torch.tensor([0.025, 0.975], dtype=torch.double))
    return dict(mean=avg(diff), interval=ci.tolist())


def skill(pred, truth, mask):
    assert truth.shape == pred.shape == mask.shape
    den = (truth * mask).square().sum(1)
    return (1 - (((pred - truth) * mask).square().sum(1) / den)).reshape(-1, 4).mean(1)


def direct(x):
    a, b = body(x).chunk(2, 1)
    return (a * b).sum(1).sign()


def state(m, z, mask, w, swap=False):
    return record(m(z, mask, w, swap=swap) if m else z)


def estimate(m, w, z, mask, swap=False):
    zm = state(m, z, mask, w, swap)
    return body(quote(zm, w)) * zm[:, 2:3]


def temporary(m, z, w, side=None):
    # Probe a fixed-width summary of pre-write tokens. No mask at query time.
    h = m.tokens(z, torch.zeros(len(z), int(z[0, 0]), dtype=torch.bool), w)
    h = h[:, : h.size(1) // 2]
    if side is not None:
        h = h.chunk(2, 1)[side]
    return F.pad(h[:, 1:].double().mean(1), (0, 1), value=1.0)


@torch.no_grad()
def isolate(z, saved, w):
    # Separate price-sensitive changes and their complement, ignoring metadata pair.
    delta = rows(saved) - rows(z)
    q = w["basis"][:, :4]
    par = (delta.double() @ q @ q.T).float()
    full = F.pad(
        (delta - par).flatten(1), (8, z.size(1) - 8 - delta.flatten(1).size(1))
    )
    return z + full, avg(delta.square().sum(2)), avg((delta - par).square().sum(2))


def panel(p, ms, w, coefs, name, initial):
    n = 128 if name == "check" else 512
    x, r, mask, t = scenes(stream(CFG[name]), CFG["examples"], n, name)
    no = torch.zeros_like(mask)
    z = encode(p, x)
    zm = encode(p, r)
    truth = body(x)
    at = direct(r)
    # Known synthetic alignment. Best linear predictor given the actual sign
    # in ordinary cases with independent flips 1/8. Use sign inferred from visible pairs.
    ref = opposite(body(r)) * at[:, None] * 0.75
    base = skill(ref, truth, mask)
    orient = t[:, None].expand_as(truth).clone()
    if name == "change":
        orient[:, torch.arange(n) % (n // 2) >= n // 4] *= -1
    opposite_case = opposite(truth) * truth * orient < 0
    halves = n // 4

    def split(q):
        f, b = body(q).chunk(2, 1)
        return (f * b).reshape(len(q), 2, halves).sum(2).sign()

    expected = torch.stack([t, -t if name == "change" else t], 1)
    ans = dict(
        n=n,
        sets=CFG["examples"],
        points=int(mask.sum()),
        arithmetic=avg(base),
        split_raw=int((split(x) == expected).reshape(-1, 8).all(1).sum()),
        methods={},
    )
    ans["initial_temp"] = int(
        group(temporary(initial, z, w) @ coefs["initial_temp"], t).sum()
    )
    ini = torch.stack(
        [temporary(initial, z, w, i) @ coefs["initial_temp"] for i in [0, 1]], 1
    )
    ans["initial_temp_split"] = int(
        (ini.sign() == expected).reshape(-1, 8).all(1).sum()
    )
    curves = {}
    for key, m in ms.items():
        pred = estimate(m, w, zm, mask)
        swapped = estimate(m, w, zm, mask, True)
        y = skill(pred, truth, mask)
        a = skill(swapped, truth, mask)
        saved = state(m, z, no, w)
        q = decode(saved, w)
        report = {}
        if m:
            tmp = coefs[key + "_temp"]
            tmp_both = torch.stack([temporary(m, z, w, i) @ tmp for i in [0, 1]], 1)
            kept, e, e0 = isolate(z, saved, w)
            report = dict(
                temp=int(group(temporary(m, z, w) @ tmp, t).sum()),
                temp_split=int(
                    (tmp_both.sign() == expected).reshape(-1, 8).all(1).sum()
                ),
                keep_null_only=int(group(summary(kept) @ coefs[key], t).sum()),
                delta_energy=e,
                null_energy=e0,
                null_quote_drift=float((quote(kept, w) - quote(z, w)).abs().max()),
            )
        score = summary(saved) @ coefs[key]
        sep = torch.stack([summary(saved, j) @ coefs[key] for j in [0, 1]], 1)
        hit = group(score, t)
        both = (sep.sign() == expected).reshape(-1, 8).all(1)
        intruder = mask & opposite_case
        raw_err = (body(q) - truth).abs()
        ans["methods"][key] = dict(
            diagnosis=report,
            skill=avg(y),
            swap=avg(a),
            sensitivity=compare(y, a),
            raw_sign=avg(score.sign() == t),
            groups=int(hit.sum()),
            split_groups=int(both.sum()),
            split_raw_accuracy=avg(sep.sign() == expected),
            four=avg((q - x).abs().amax(2) < 0.5),
            decoded_arithmetic=int((split(q) == expected).reshape(-1, 8).all(1).sum()),
            discordant=int(intruder.sum()),
            discordant_hit=avg(raw_err[intruder] < 0.5),
            against_simple=compare(y, base),
        )
        curves[key] = dict(skill=y, groups=hit, split=both)
    ans["comparisons"] = {
        f"{k}_{j}": {q: compare(v, curves[j][q]) for q, v in curves[k].items()}
        for k, j in [
            ("cross", "ordinary"),
            ("ordinary", "local"),
            ("cross", "local"),
            ("ordinary", "prior"),
            ("cross", "prior"),
            ("ordinary_detach", "ordinary"),
            ("cross_detach", "cross"),
            ("ordinary_detach", "prior"),
            ("cross_detach", "prior"),
            ("ordinary_detach", "local"),
            ("cross_detach", "local"),
        ]
    }
    # Keep all signed group errors and identities available for a paired audit.
    ans["paired"] = {
        k: {q: v.tolist() for q, v in tab.items()} for k, tab in curves.items()
    }
    return ans


def details(p, ms, w):
    b = CFG["examples"]
    x, tick = candles(stream(CFG["price"]), b, 512)
    far = x.clone()
    recent = x.clone()
    idx = torch.arange(b)
    pos = torch.randint(0, 128, (b,), generator=stream(CFG["jump"]))
    which = 1 + idx % 2
    diff = tick[:, 0] * (3 - 2 * which)
    far[idx, pos, which] += diff
    recent[idx, pos + 384, which] += diff
    z = [encode(p, u) for u in (x, far, recent)]
    no = torch.zeros(x.shape[:2], dtype=torch.bool)
    out = {}
    for k, m in ms.items():
        y, f, r = [decode(state(m, v, no, w), w) for v in z]
        d = price(x, y, tick)
        for tag, label, new in [("old", far, f), ("new", recent, r)]:
            # Require response at the right address and no half-tick spill elsewhere.
            err = ((new - y) - (label - x)).abs() / tick[:, :, None]
            ok = err.flatten(1).amax(1) < 0.5
            d[tag + "_hits"] = int(ok.sum())
            d[tag + "_response"] = avg(ok)
        d["flat_edges"] = int((x[:, :, 3].diff(dim=1) == 0).sum())
        d["flat_false_half"] = avg(
            (y[:, :, 3].diff(dim=1).abs() >= 0.5 * tick)[x[:, :, 3].diff(dim=1) == 0]
        )
        out[k] = d
    return out


@torch.no_grad()
def evaluate(p, ms, w, seed):
    for m in ms.values():
        m.eval()
    from .update import Writer

    with torch.random.fork_rng():
        torch.manual_seed(seed)
        initial = Writer("ordinary").eval()
    all_ms = {**ms, "prior": None}
    x, _, mask, t = scenes(stream(CFG["probe"]), CFG["calibration"], 128, "probe")
    z = encode(p, x)
    coefs = {}
    for k, m in all_ms.items():
        a = summary(state(m, z, torch.zeros_like(mask), w))
        coefs[k] = torch.linalg.lstsq(a, t.double(), driver="gelsd").solution
        if m:
            coefs[k + "_temp"] = torch.linalg.lstsq(
                temporary(m, z, w), t.double(), driver="gelsd"
            ).solution
    coefs["initial_temp"] = torch.linalg.lstsq(
        temporary(initial, z, w), t.double(), driver="gelsd"
    ).solution
    res = {
        q: panel(p, all_ms, w, coefs, q, initial)
        for q in ["check", "long", "change", "null"]
    }
    res["details"] = details(p, all_ms, w)
    return res, coefs


def judge(stats):
    d = stats["details"]
    ret = {}
    floors = dict(
        four=0.98,
        early=0.98,
        recent=0.98,
        first=0.90,
        one=0.98,
        turn_recall=0.90,
        old_response=0.95,
        new_response=0.95,
    )
    for k in ("ordinary", "cross", "local"):
        safe = all(
            d[k][name] >= max(limit, d["prior"][name] - 0.02)
            for name, limit in floors.items()
        )
        safe &= d[k]["turn_false"] <= min(0.30, d["prior"]["turn_false"] + 0.02)
        safe &= d[k]["flat_false_half"] <= 0.02
        full = True
        context = True
        transfer = True
        for p in ("check", "long", "change"):
            r = stats[p]["methods"][k]
            full &= min(r["four"], r["discordant_hit"]) >= 0.98
            if p == "change":
                transfer &= (
                    r["split_groups"] >= 96
                    and k != "local"
                    and stats[p]["comparisons"][k + "_prior"]["split"]["interval"][0]
                    > 0
                )
                continue
            context &= r["skill"] >= 0.25 and r["sensitivity"]["interval"][0] > 0
            context &= (
                k != "local"
                and stats[p]["comparisons"][k + "_local"]["skill"]["interval"][0] > 0
            )
            transfer &= (
                r["groups"] >= 96
                and k != "local"
                and stats[p]["comparisons"][k + "_prior"]["groups"]["interval"][0] > 0
            )
        ret[k] = dict(
            price=safe and full,
            conditional=context,
            probe=transfer,
            null_not_overcorrected=stats["null"]["methods"][k]["skill"] >= -0.05,
        )

    def better(c):
        return c["mean"] >= 0.02 and c["interval"][0] > 0

    for k in ["ordinary", "cross"]:
        ret[k + "_gradient_cost"] = all(
            stats[j]["comparisons"][k + "_detach_" + k]["skill"]["mean"] >= 0.10
            and stats[j]["comparisons"][k + "_detach_" + k]["skill"]["interval"][0] > 0
            for j in ("check", "long")
        )
    ret["extra_gate"] = (
        all(ret["cross"].values())
        and all(
            better(stats[p]["comparisons"]["cross_ordinary"]["skill"])
            and stats[p]["methods"]["cross"]["groups"]
            >= stats[p]["methods"]["ordinary"]["groups"]
            for p in ("check", "long")
        )
        and (
            stats["change"]["methods"]["cross"]["split_groups"]
            >= stats["change"]["methods"]["ordinary"]["split_groups"]
        )
    )
    return ret
