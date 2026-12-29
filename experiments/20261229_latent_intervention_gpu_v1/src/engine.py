"""Frozen execution. Construction, scoring and retrospective grading have separate inputs."""

from dataclasses import replace
import numpy as np
from .inference import encode_batch, decode, batch
from .trace import trace, directions, transfer, reference_queries
from .effects import intervene, legality, turns
from .scoring import section
from .switches import features


def small(pair, n):
    # Smoke checks exercise the real path with multiple products, no dev scores.
    count = pair.count
    sel = np.unique(pair.product[:count], return_index=True)[1][:n]
    idx = np.r_[sel, sel + count]
    return replace(
        pair,
        **{
            k: getattr(pair, k)[idx]
            for k in ["idx", "loc", "product", "blocks", "tick", "exposure"]
        },
    )


def raw_record(q):
    return features(np.rint(q * 1e4).astype("i8"))[1].reshape(len(q), -1)


def raw_reference(tape, pair):
    q = pair.inputs(tape, np.arange(pair.count))
    arr = raw_record(q.reshape(-1, 512, 4)).reshape(4, len(q[0]), -1).transpose(1, 0, 2)
    v = directions(arr)
    if v["joint"].any():
        raise ValueError("raw interaction")
    donor = v["sum"].reshape(-1, 512, 4).copy()
    row = np.arange(pair.count)[:, None]
    donor[row, pair.loc[: pair.count, [0, 2]], :] = 0
    # With the two targets removed the only nonzero coordinates are supply sites.
    supply = donor.reshape(pair.count, -1)
    return dict(
        raw_sum=v["sum"],
        raw_supply=supply,
        raw_target=v["sum"] - supply,
        raw_early=v["early"],
        raw_late=v["late"],
    )


def aligned(ref, target, p, products, key):
    d = transfer(ref[key], p, products)
    return (target * d).sum(1)


def study(tape, source, later, net, zero, products, probe=False):
    assert tape[source.idx + 511, 0].max() < tape[later.idx, 0].min()
    raw = {"products": products}
    p = source.product[: source.count]
    for tag, pair in [("source", source), ("later", later)]:
        for field in ["idx", "loc", "product", "blocks", "tick", "exposure"]:
            raw[tag + "_" + field] = getattr(pair, field)
    for kind, model in [("trained", net), ("zero", zero)]:
        for tag, pair in [("source", source), ("later", later)]:
            records, rows, err = trace(model, tape, pair)
            raw[f"{tag}_{kind}_layers"] = rows
            raw[f"{tag}_{kind}_linearity"] = err
            if tag == "source":
                refs = reference_queries(records[:, :, 3:], source, rows[:, -1, 6])
                for key, vec in refs.items():
                    if kind == "zero" and key not in ("joint", "early", "late"):
                        continue
                    label = key if kind == "trained" else "zero_" + key
                    raw["ref_" + label] = transfer(vec, p, products)
                    raw["weak_" + label] = (vec == 0).all(1)
            else:
                v = directions(records[:, :, 3:])
                v["joint"] *= rows[:, -1, 6, None]
                for key, name in [
                    ("joint", "alignment"),
                    ("early", "early"),
                    ("late", "late"),
                ]:
                    a = aligned(refs, v[key], p, pair.product, key)
                    if key == "joint":
                        (
                            raw[kind + "_switch_alignment"],
                            raw[kind + "_null_alignment"],
                        ) = np.split(a, 2)
                    else:
                        raw[kind + "_single_" + name] = a
                if kind == "trained":
                    raw.update(intervene(net, tape, pair, records, refs, p, probe))
    for field, vec in raw_reference(tape, source).items():
        raw["ref_" + field] = transfer(vec, p, products)
    return raw


def score(z, products, vector, roster):
    if z.ndim != 2 or z.shape[1] != vector.shape[1] or len(z) != len(products):
        raise ValueError("content layout")
    out = np.zeros(len(z), dtype="f8")
    if not np.isin(products, roster).all() or len(np.unique(roster)) != len(roster):
        raise ValueError("uncovered product")
    for code, v in zip(roster, vector, strict=True):
        pick = products == code
        if pick.any():
            out[pick] = z[pick].astype("f8") @ v
    assert np.isfinite(out).all()
    return out


def natural_scores(net, zero, price, products, refs, cell_keys):
    # This function has no candidate pairs, answer, target selection or label argument.
    a = encode_batch(net, price)
    b = encode_batch(zero, price)
    u = raw_record(price)
    s = {}
    for k in cell_keys:
        r = refs[k]
        for name, d in r.items():
            if not name.startswith("ref_"):
                continue
            title = name[4:]
            x = (
                u
                if title.startswith("raw_")
                else (b if title.startswith("zero_") else a)[:, 3:]
            )
            if x.shape[1] != (2048 if title.startswith("raw_") else 4093):
                raise ValueError(name)
            s[k + "_" + title] = score(x, products, d, r["products"])
    # Locked cross-span check, never used to choose the primary span.
    for k in cell_keys:
        alt = [
            s[name + "_joint"] for name in cell_keys if name[-1] == k[-1] and name != k
        ]
        if alt:
            s[k + "_cross_span"] = np.mean(alt, axis=0)
    return s, a


def score_panel(net, zero, w, refs, cells, *, witness=False):
    out = {}
    # The original decoder provides a separate price baseline only.
    for s in batch(len(w)):
        scores, records = natural_scores(
            net, zero, w.price[s], w.product[s], refs, cells
        )
        decoded = decode(net, records)
        for k, (n, side) in cells.items():
            a, b = section(decoded, n, side)
            scores[k + "_decoded"] = b.max(1) - a.max(1)
        for k, v in scores.items():
            out.setdefault(k, []).append(v)
        for name, v in price_metrics(w.price[s], decoded, w.tick[s]).items():
            out.setdefault("price_" + name, []).append(v)
        if s.start % 2048 == 0:
            print(
                "Training witness" if witness else "Unfiltered scores",
                s.stop,
                "/",
                len(w),
                flush=True,
            )
    result = {k: np.concatenate(v) for k, v in out.items()}
    assert all(len(v) == len(w) for v in result.values())
    return result


def price_metrics(q, y, tick):
    delta = 1e4 * np.abs(np.log(y / q))
    mask = tick > 0
    unit = np.where(mask, tick, 1)[:, None, None]
    ok = (np.abs(y - q) < 0.5 * unit).all(2)
    t = turns(np.rint(q[:, :, 3] / unit[:, :, 0]))
    pred = turns(np.rint(y[:, :, 3] / unit[:, :, 0]))
    n = (t != 0).sum(1)
    return dict(
        mae_bp=delta.mean((1, 2)),
        legal=legality(y).astype(float),
        joint=np.where(mask, ok.mean(1), np.nan),
        recall=np.where(
            mask & (n > 0), ((t == pred) & (t != 0)).sum(1) / np.maximum(n, 1), np.nan
        ),
        false_rate=np.where(
            mask & ((t == 0).sum(1) > 0),
            ((t == 0) & (pred != 0)).sum(1) / np.maximum((t == 0).sum(1), 1),
            np.nan,
        ),
    )
