from .identity import CFG
import torch
import torch.nn.functional as F
from .data import material, stream, candles, fraction
from .readout import decode, quote as original
from .price import avg, price as prices
from .store import requests, price, quote, target, record, local_features, codes, pack


@torch.no_grad()
def encode(m, x):
    return torch.cat([m.encode(a) for a in x.split(6)])


def archive(m, z, x, w):
    return record(pack(z, m.writer(local_features(x)), w))


def interval(x):
    ids = torch.randint(
        len(x), (CFG["resamples"], len(x)), generator=stream(CFG["resample_seed"])
    )
    return (
        x.double()[ids]
        .mean(1)
        .quantile(torch.tensor([0.025, 0.975], dtype=torch.double))
        .tolist()
    )


def diff(a, b):
    v = a.double() - b.double()
    return dict(mean=avg(v), interval=interval(v))


def reductions(a, b):
    ids = torch.randint(
        len(a), (CFG["resamples"], len(a)), generator=stream(CFG["resample_seed"])
    )
    v = 1.0 - a.double()[ids].mean(1) / b.double()[ids].mean(1)
    return dict(
        mean=1.0 - avg(a) / avg(b),
        interval=v.quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist(),
    )


def arithmetic(x):
    g = fraction(x)
    return g[:, 1:].sign() * g[:, :-1].sign()


def simple(x):
    return arithmetic(x)[:, 64:].mean(1, keepdim=True) * fraction(x)[:, 1:63:3].sign()


def fit(c, t):
    x = F.pad(c.double().mean(1), (0, 1), value=1.0)
    return torch.linalg.lstsq(x, t.double(), driver="gelsd").solution


def score(c, w):
    return F.pad(c.double(), (0, 1), value=1.0) @ w


def chunk(c):
    # Four disjoint 128-bar windows. Remove exactly the three crossing cells.
    return torch.cat([c[:, i : i + 127] for i in range(0, c.size(1), 128)], 0)


def whole(x):
    return torch.cat(x.split(128, 1), 0)


def probe(s):
    # Direction of initial and final periods is not read when locating the break.
    t = (s - s.mean(1, keepdim=True)).cumsum(1)
    return t[:, :-1].abs().argmax(1) + 2


def location(s, t, where):
    est = probe(s)
    rows = torch.arange(s.size(1))[None, :] + 1
    before = rows < est[:, None]
    pre = (s * before).sum(1)
    post = (s * ~before).sum(1)
    error = (est - where).abs()
    return (
        error,
        ((error <= 16) & (pre.sign() == t.sign()) & (post.sign() == -t.sign())).float(),
        est,
    )


def protection(q, z, x, w, rho=None):
    old = decode(z, w)
    raw = original(z, w) * z[:, 2, None, None]
    drift = (quote(q, w) - raw).abs().max()
    assert torch.isfinite(drift)
    extra = {}
    if rho is not None and (rho != 0).all():
        contrary = arithmetic(x) * rho[:, None] < 0
        extra = dict(contrary=int(contrary.sum()))
        for name, y in [("observed", price(q, w)), ("original", old)]:
            hit = (y[:, 1:] - x[:, 1:]).abs().amax(2) < 0.5
            extra[name] = avg(hit[contrary])
    return dict(
        **extra,
        drift=float(drift),
        four=avg((price(q, w) - x).abs().amax(2) < 0.5),
        old_four=avg((old - x).abs().amax(2) < 0.5),
    )


def read_panel(x, t, m, ms, w, coefs, beta):
    z = encode(m, x)
    y = target(whole(x))
    scorers = {"simple": arithmetic(x).double()}
    errors = {"zero": y, "simple": simple(whole(x)) * beta - y}
    summaries = {}
    for k, writer in ms.items():
        q = archive(writer, z, x, w)
        summaries[k] = protection(q, z, x, w, t)
        c = codes(q)
        scorers[k] = score(c, coefs[k])
        errors[k] = writer.ask(chunk(c)) - y
        errors[k + "_swap"] = writer.ask(chunk(c), swap=True) - y
    groups = {
        k: v.square().mean(1).reshape(-1, len(x)).mean(0) for k, v in errors.items()
    }
    # No labels available to the readers. The relation intensity is checked after scoring.
    slope = {k: (s.mean(1) - t).square() for k, s in scorers.items()}
    return dict(
        states=summaries,
        loss={k: avg(v) for k, v in groups.items()},
        slope={k: avg(v) for k, v in slope.items()},
        hidden_gain={
            k: reductions(groups["learn"], v) for k, v in groups.items() if k != "learn"
        },
        slope_gain={
            k: reductions(slope["learn"], v) for k, v in slope.items() if k != "learn"
        },
        paired={
            a: {k: v.tolist() for k, v in t0.items()}
            for a, t0 in [("loss", groups), ("slope", slope)]
        },
    )


def change(m, ms, w, coefs):
    x, t, where = material(CFG["switch"], CFG["examples"], 512, "switch")
    z = encode(m, x)
    s = {"simple": arithmetic(x).double()}
    safe = {}
    for k, model in ms.items():
        q = archive(model, z, x, w)
        safe[k] = protection(q, z, x, w)
        s[k] = score(codes(q), coefs[k])
    old = decode(z, w)
    s["decoded"] = arithmetic(old).double()
    a = {k: location(v, t, where) for k, v in s.items()}
    return dict(
        states=safe,
        summary={
            k: dict(median=float(e.median()), mae=avg(e), correct=int(ok.sum()))
            for k, (e, ok, _) in a.items()
        },
        contrasts={k: diff(a["learn"][1], v[1]) for k, v in a.items() if k != "learn"},
        paired={
            k: dict(error=e.tolist(), ok=ok.tolist(), estimate=est.tolist())
            for k, (e, ok, est) in a.items()
        },
        truth=where.tolist(),
        example=dict(
            rho=float(t[0]),
            x=x[0, :, 3].tolist(),
            series={k: v[0].tolist() for k, v in s.items()},
        ),
    )


def detail(m, ms, w):
    b = 128
    x, tick = candles(stream(CFG["price"]), b, 512)
    idx = torch.arange(b)
    pos = torch.randint(0, 128, (b,), generator=stream(CFG["jump"]))
    which = 1 + idx % 2
    vals = [x]
    for j in (0, 384):
        v = x.clone()
        v[idx, pos + j, which] += tick[:, 0] * (3 - 2 * which)
        vals.append(v)
    z = [encode(m, v) for v in vals]
    out = {}
    for k, model in {**ms, "prior": None}.items():
        if model:
            saved = [archive(model, f, v, w) for f, v in zip(z, vals)]
            y, f, r = [price(u, w) for u in saved]
            drift = max(
                float(
                    (
                        (quote(u, w) - original(v, w) * v[:, 2, None, None])
                        / tick[:, :, None]
                    )
                    .abs()
                    .max()
                )
                for u, v in zip(saved, z)
            )
        else:
            y, f, r = [decode(u, w) for u in z]
            drift = 0.0
        d = prices(x, y, tick)
        d["max_drift_ticks"] = drift
        for tag, label, new in [("far", vals[1], f), ("recent_response", vals[2], r)]:
            err = ((new - y) - (label - x)).abs() / tick[:, :, None]
            d[tag] = avg(err.flatten(1).amax(1) < 0.5)
        d["matter_false"] = avg(
            (y[:, :, 3].diff(dim=1).abs() >= tick * 0.5)[x[:, :, 3].diff(dim=1) == 0]
        )
        out[k] = d
    return out


def wall(m, ms, w):
    x, _, _ = material(151039, 24, 128, "vary")
    alt = x.clone()
    # Change every questioned bar, translate the entire suffix accordingly.
    shift = torch.zeros_like(x[:, :, 0])
    shift[:, 2:64:3] = 3.0
    alt += shift.cumsum(1)[:, :, None]
    alt[:, :, 0] -= shift
    alt[:, :, 2] = torch.minimum(alt[:, :, 2], alt[:, :, 0])
    assert not torch.equal(target(x), target(alt))
    z, z2 = encode(m, x), encode(m, alt)
    assert not torch.equal(z[:, 2], z2[:, 2])
    for model in ms.values():
        s0, s1 = archive(model, z, x, w), archive(model, z2, alt, w)
        for a, b in zip(requests(codes(s0)), requests(codes(s1))):
            assert torch.equal(a, b)
        assert torch.equal(model.ask(codes(s0)), model.ask(codes(s1)))
    return dict(
        hidden_prices_changed=int((target(x) != target(alt)).sum()),
        all_views_equal=True,
    )


@torch.no_grad()
def evaluate(m, ms, w, beta):
    for model in ms.values():
        model.eval()
    x, t, _ = material(CFG["probe"], CFG["calibration"], 128, "unit")
    z = encode(m, x)
    coef = {k: fit(codes(archive(model, z, x, w)), t) for k, model in ms.items()}
    out = {}
    for n, v in [
        (128, "unit"),
        (128, "vary"),
        (512, "unit"),
        (512, "vary"),
        (512, "null"),
    ]:
        x, t, _ = material(
            CFG["null"] if v == "null" else CFG["test"], CFG["examples"], n, v
        )
        out[v + str(n)] = read_panel(x, t, m, ms, w, coef, beta)
    out["switch"] = change(m, ms, w, coef)
    out["detail"] = detail(m, ms, w)
    out["wall"] = wall(m, ms, w)
    return out, coef


def judge(a):
    q = a["detail"]["learn"]
    floors = dict(
        early=0.98,
        recent=0.98,
        four=0.98,
        one=0.98,
        first=0.90,
        turn_recall=0.90,
        far=0.95,
        recent_response=0.95,
    )
    keep = all(
        q[k] >= max(v, a["detail"]["prior"][k] - 0.02) for k, v in floors.items()
    )
    keep &= (
        q["turn_false"] <= min(0.30, a["detail"]["prior"]["turn_false"] + 0.02)
        and q["matter_false"] <= 0.02
        and q["max_drift_ticks"] <= 0.002
    )
    for k in a:
        if k in ("detail", "wall"):
            continue
        u = a[k]["states"]["learn"]
        if "contrary" in u:
            keep &= u["observed"] >= max(0.98, u["original"] - 0.02)
        keep &= u["drift"] <= 0.002 and u["four"] >= max(0.98, u["old_four"] - 0.02)

    def plus(t, min_gain):
        return t["mean"] >= min_gain and t["interval"][0] > 0

    contexts = all(
        plus(a[panel]["hidden_gain"][control], 0.02)
        for panel in ("unit128", "vary128", "unit512", "vary512")
        for control in ("local", "learn_swap")
    )
    lift = all(
        plus(a[panel]["hidden_gain"]["fixed"], 0.02) for panel in ("unit128", "vary512")
    )
    null = a["null512"]["hidden_gain"]["zero"]["mean"] >= -0.05
    sw = a["switch"]
    transfer = (
        sw["summary"]["learn"]["correct"] >= 192
        and plus(sw["contrasts"]["fixed"], 0.05)
        and plus(a["vary512"]["slope_gain"]["fixed"], 0.05)
    )
    beats = plus(sw["contrasts"]["simple"], 0.02) and plus(
        a["vary512"]["hidden_gain"]["simple"], 0.01
    )
    return dict(
        price=keep,
        context=contexts,
        beyond_fixed=lift,
        null_safe=null,
        transfer=transfer,
        beyond_arithmetic=beats,
    )
