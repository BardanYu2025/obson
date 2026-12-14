"""Evaluation only. Three untrained relations to the sloping chord of a completed path."""

import hashlib

import numpy as np

QUESTIONS = ("order", "duration", "recurrence")


def challenge(ohlc):
    n = ohlc.shape[1]
    if n not in (64, 512) or ohlc.shape[2] != 4:
        raise ValueError("Wrong challenge scale")
    p = np.log(ohlc.astype("f8"))
    start = p[:, :1, 0]
    width = p[:, :, 1].max(1) - p[:, :, 2].min(1)
    chord = start + np.arange(1, n + 1)[None, :] * (p[:, -1:, 3] - start) / n
    x = ((p[:, :-1, 3] - chord[:, :-1]) / np.where(width > 0, width, 1)[:, None]).round(
        9
    )
    hi = x.max(1)
    lo = x.min(1)
    ok = (width > 0) & (hi >= 0.10) & (lo <= -0.10)
    unique = ((x == hi[:, None]).sum(1) == 1) & ((x == lo[:, None]).sum(1) == 1)
    order = np.where(ok & unique, x.argmax(1) < x.argmin(1), -1)
    u = x > 0
    d = x < 0
    ids = np.arange(1, n)

    def longest(mask):
        return (ids - np.maximum.accumulate((~mask) * ids, axis=1)).max(1)

    top, bottom = longest(u), longest(d)
    # Neither answer can be read directly from total time on one side.
    balanced = (u.sum(1) >= 22 * (n // 64)) & (d.sum(1) >= 22 * (n // 64))
    duration = np.where(ok & balanced & (top != bottom), top > bottom, -1)
    signs = (x >= 0.35 * hi[:, None]).astype("i8") - (x <= 0.35 * lo[:, None])
    last = np.maximum.accumulate(np.where(signs != 0, ids, 0), axis=1)
    sides = np.take_along_axis(np.pad(signs, ((0, 0), (1, 0))), last, 1)
    turns = (sides[:, :-1] * sides[:, 1:] < 0).sum(1)
    recurrence = np.where(ok, turns >= 3, -1)
    return dict(order=order, duration=duration, recurrence=recurrence)


def tag(prefix, question):
    return f"{prefix}_{question}"


def labels_for_market(m, p):
    out = {}
    for n in (64, 512):
        parts = []
        for i in range(0, len(p["addr"]), 512):
            rows = p["addr"][i : i + 512]
            x = np.stack([m.get(a, 512)["value"][-n:, :4] for a in rows])
            parts.append(challenge(x))
        for k in QUESTIONS:
            out[tag(n, k)] = np.concatenate([v[k] for v in parts])
    return out


def inventory(m, p):
    items = labels_for_market(m, p)
    result = {}
    for key, a in items.items():
        result[key] = dict(
            classes=[int((a == k).sum()) for k in (0, 1)],
            blocks=[len(np.unique(p["block"][a == k])) for k in (0, 1)],
            sha256=hashlib.sha256(a.astype("<i8").tobytes()).hexdigest(),
        )
    return result


def extras(m, p, tmp, split):
    # Store reference paths out of core. The scoring process never needs the market object.
    dest = np.lib.format.open_memmap(
        tmp / (split + "-ohlc.npy"),
        mode="w+",
        dtype="<f8",
        shape=(len(p["addr"]), 512, 4),
    )
    for i in range(0, len(dest), 256):
        dest[i : i + 256] = np.stack(
            [m.get(a, 512)["value"][:, :4] for a in p["addr"][i : i + 256]]
        )
    dest.flush()
    return labels_for_market(m, p)


def proxy(global_facts, fields):
    """An equal-width arithmetic comparator, not a training target or an encoder."""
    from .events import HEAD

    rng = np.random.default_rng(20261214)

    def project(i):
        v = np.concatenate(
            [
                z[:, i * w : (i + 1) * w]
                for z, w in zip(fields[:4], HEAD[:4], strict=True)
            ],
            1,
        )
        y = (v - v.mean(1, keepdims=True)) @ rng.normal(size=(v.shape[1], 22)).astype(
            "f4"
        )
        return y / np.maximum(1.0e-6, np.linalg.norm(y, axis=1, keepdims=True))

    return np.column_stack(
        [global_facts.astype("f4"), fields[4], project(0), project(1)]
    )


def reference_features(raw, n, indices):
    import torch

    from .events import interval_targets
    from .geometry import shape_facts

    feats = []
    whole = []
    coarse = []
    direct = []
    for i in range(0, len(indices), 256):
        x = np.log(raw[indices[i : i + 256], -n:, :])
        lo = x[:, :, 2].min(1)
        high = x[:, :, 1].max(1)
        z = (x - lo[:, None, None]) / np.maximum(high - lo, 1e-10)[:, None, None]
        whole.append(z.reshape(len(z), -1))
        feats.append(shape_facts(torch.from_numpy(1.0e4 * x))[0].numpy())
        direct.append(
            proxy(
                feats[-1],
                [
                    item.numpy()
                    for item in interval_targets(torch.from_numpy(x * 1.0e4))
                ],
            )
        )
        c = z[:, :, 3]
        o = z[:, 0, 0]
        gap = c[:, :-1] - (
            o[:, None] + np.arange(1, n)[None, :] * (c[:, -1] - o)[:, None] / n
        )
        # A shortcut gets unsigned travel, extrema and side occupancy, never the time order.
        coarse.append(
            np.column_stack(
                [
                    o,
                    c[:, -1],
                    c.mean(1),
                    c.std(1),
                    np.abs(np.diff(c)).sum(1),
                    gap.max(1),
                    gap.min(1),
                    (gap > 1e-9).mean(1),
                    (gap < -1e-9).mean(1),
                ]
            )
        )
    return dict(
        facts=np.concatenate(feats),
        raw=np.concatenate(whole),
        shortcut=np.concatenate(coarse),
        proxy=np.concatenate(direct).astype("f8"),
    )


def grade(
    train, test, bank, query, root_bank, root_query, raw_bank, raw_query, initial
):
    from .transfer import ba, compare, hits, nested, ridge

    outcomes = {}
    report = {}
    for n, u, v in [(64, bank, query), (512, root_bank, root_query)]:
        if not all(
            np.isfinite(x).all() and x.shape == (len(p["addr"]), 256)
            for x, p in ((u, train), (v, test))
        ):
            raise ValueError("Invalid vector panel")
        for question in QUESTIONS:
            key = tag(n, question)
            labels = train[key]
            truth = test[key]
            good = np.flatnonzero(labels >= 0)
            ids = np.flatnonzero(truth >= 0)
            if (
                min(np.bincount(labels[good], minlength=2)) < 512
                or min(np.bincount(truth[ids], minlength=2)) < 1
            ):
                report[key] = dict(status="insufficient_support")
                continue
            idx = good[nested(labels[good])]
            y = truth[ids]
            blocks = test["block"][ids]

            def fit(x, t):
                return ridge(x, t, labels[idx], np.arange(1024), 1024)

            a = reference_features(raw_bank, n, idx)
            b = reference_features(raw_query, n, ids)
            preds = {k: fit(a[k], b[k]) for k in a}
            ib, iq = initial[:2] if n == 64 else initial[2:]
            preds["initial"] = fit(
                ib[idx, :192].astype("f8"), iq[ids, :192].astype("f8")
            )
            pred = fit(u[idx, :192].astype("f8"), v[ids, :192].astype("f8"))
            preds["shifted"] = np.roll(pred, 1)
            checks = {k: compare(pred, w, y, blocks) for k, w in preds.items()}
            report[key] = dict(
                status="scored",
                windows=len(ids),
                scores={
                    k: ba(hits(x, y), y) for k, x in dict(state=pred, **preds).items()
                },
                checks=checks,
            )
            for k, value in dict(
                query=test["addr"][ids],
                bank=train["addr"][idx],
                prediction=pred,
                label=y,
                block=blocks,
                **preds,
            ).items():
                outcomes[key + "_" + k] = value
    return outcomes, report


def paired(answers, reports, history):
    from .transfer import compare

    output = {}
    for n in (64, 512):
        for k in QUESTIONS:
            key = tag(n, k)
            checks = {}
            for seed in (42, 43):
                a, b = [f"{arm}-{seed}" for arm in ("rank", "event")]
                old = reports[a]["process"][key]
                new = reports[b]["process"][key]
                if any(r.get("status") != "scored" for r in (old, new)):
                    checks[str(seed)] = {"support": False}
                    continue
                for name in (
                    "query",
                    "bank",
                    "label",
                    "block",
                    "facts",
                    "raw",
                    "shortcut",
                    "proxy",
                    "initial",
                ):
                    if not np.array_equal(
                        answers[a][key + "_" + name], answers[b][key + "_" + name]
                    ):
                        raise ValueError("Unpaired challenge " + key)
                pred = answers[b][key + "_prediction"]
                effect = compare(
                    pred,
                    answers[a][key + "_prediction"],
                    answers[b][key + "_label"],
                    answers[b][key + "_block"],
                )
                supported = effect["support"] and all(
                    c["support"] for c in new["checks"].values()
                )
                result = dict(
                    support=supported,
                    event=new["scores"]["state"],
                    rank=old["scores"]["state"],
                    effect=effect,
                )
                if supported:

                    def positive(c, margin=0.02):
                        return c["gain"] >= margin and c["lower_family"] > 0

                    readable = result["event"] >= 0.60 and positive(
                        new["checks"]["shifted"], 0.05
                    )
                    result["readable"] = bool(readable)
                    result["training_gain"] = bool(
                        readable and positive(new["checks"]["initial"])
                    )
                    result["better_than_rank"] = bool(
                        result["training_gain"] and positive(effect)
                    )
                    result["beats_simple"] = bool(
                        readable
                        and all(
                            positive(new["checks"][ref])
                            for ref in ("shortcut", "raw", "facts", "proxy")
                        )
                    )
                checks[str(seed)] = result
            if not all(row["support"] for row in checks.values()):
                output[key] = dict(status="insufficient_support", seeds=checks)
                continue
            output[key] = dict(
                status="scored",
                seeds=checks,
                **{
                    tag: all(r[tag] for r in checks.values())
                    for tag in (
                        "readable",
                        "training_gain",
                        "better_than_rank",
                        "beats_simple",
                    )
                },
            )
    primary = [output[tag(64, k)] for k in QUESTIONS]
    protected = all(
        c.get("history_protected")
        and c["search"]["gain"] >= -0.02
        and c["probe"]["gain"] >= -0.02
        and c["repeat"]["gain"] >= -0.02
        for c in history.values()
    )
    if any(x["status"] != "scored" for x in primary) or any(
        "history_protected" not in c for c in history.values()
    ):
        verdict = "insufficient_support"
    else:
        verdict = (
            "passed"
            if protected
            and all(x["readable"] for x in primary)
            and sum(x["better_than_rank"] for x in primary) >= 2
            and all(
                r["effect"]["gain"] >= -0.02
                for x in primary
                for r in x["seeds"].values()
            )
            else "not_passed"
        )
    return dict(by_question=output, prior_protected=protected, primary_64=verdict)
