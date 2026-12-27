"""Frozen, external checks. Calibration rows and development windows never mix."""

import hashlib
import numpy as np

from .standalone import (
    SOURCES,
    K,
    REG,
    apply_probe,
    auc,
    cells,
    cosine,
    cross,
    fit_probes,
    levels,
    order,
    payload,
    pool,
    quotes,
    unit,
)
from .identity import CFG, atomic
from .trials import archive, load_npz


def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def matching(panel):
    """Bind a common label-blind candidate set before any fit or model scoring."""
    r = panel.fit_rows
    t = panel.rows["development"]

    def data(rows):
        values = []
        labels = []
        for i in range(0, len(rows), 512):
            q, _ = panel.arrays(rows[i : i + 512])
            values.append(quotes(q)["summary"])
            labels.append(order(q[:, :, 1:3]))
        return (
            np.concatenate(values),
            np.array([row[0] for row in rows]),
            np.concatenate(labels),
        )

    a, p, u = data(r)
    b, s, v = data(t)
    ids, dist = pool(a, b, p, s)
    live = b[:, 0] != 0
    assert (p[ids[live]] != s[live, None]).all()
    assert (np.sign(a[ids[live], 0]) == np.sign(b[live, :1])).all()
    # Counts only. No query answers, candidate labels or distances go into the probe.
    labels = u[ids]
    matched = (labels > 0).any(1) & (labels < 0).any(1)
    valid = cells(b[:, 0], v) & matched[:, None]
    report = dict(
        k=K,
        ridge=REG,
        gallery=len(r),
        calibration_cells=cells(a[:, 0], u).sum(0).tolist(),
        natural_cells=cells(b[:, 0], v).sum(0).tolist(),
        shared_cells=valid.sum(0).tolist(),
        ids=checksum(ids.astype("<i8")),
        query_truth=checksum(v),
        gallery_truth=checksum(u),
    )
    return report, ids, dist


def learn(panel, folder, content, initial):
    """Only calibration examples reach the affine fit. No development labels."""
    q, _ = panel.arrays(panel.fit_rows)
    x = quotes(q)
    y = order(q[:, :, 1:3])
    g = cells(x["summary"][:, 0], y)
    price_levels = levels(x["raw"])
    x.update(content=content, initial=initial)
    if content.shape != initial.shape or content.shape != (len(q), 4093):
        raise ValueError("wrong calibration width")
    out = dict(content=content, initial=initial)
    stats = {}
    for key in SOURCES:
        w, error = fit_probes(x[key], y, g, price_levels)
        out["w_" + key] = w
        fitted = apply_probe(x[key], w)
        stats[key] = dict(
            relative_residual=error,
            order_parameters=len(w),
            interval_parameters=len(w) * 8,
            control_parameters=len(w),
            calibration_only=[
                float((np.sign(fitted[m, 0]) == y[m]).mean()) for m in g.T
            ],
        )
    path = folder / "external.npz"
    with atomic(path) as p:
        with p.open("wb") as f:
            np.savez(f, **out)
    reread = load_npz(path)
    for key, a in out.items():
        np.testing.assert_array_equal(reread[key], a)
    return dict(
        fits=stats,
        calibration_windows=len(y),
        order_examples=int(g.sum()),
        zero_original_updates=True,
    )


class External:
    """One visit per natural query. Never consume a manipulated example."""

    def __init__(self, panel, folder):
        self.panel = panel
        self.at = 0
        self.out = {}
        weights = load_npz(folder.parent / "fit" / "external.npz")
        r, _ = panel.arrays(panel.fit_rows)
        gallery = quotes(r)
        self.labels = order(r[:, :, 1:3])
        gallery.update(content=weights.pop("content"), initial=weights.pop("initial"))
        self.bank = {k: unit(gallery[k]) for k in SOURCES}
        self.weights = weights

    def add(self, sl, z, zero, q, scores):
        if sl.start != self.at or len(q) != len(z) or len(q) != len(zero):
            raise ValueError("misaligned query")
        n = len(z)
        ids = self.panel.candidates[self.at : self.at + n]
        self.at += n
        x = quotes(q)
        x.update(content=payload(z), initial=payload(zero))

        def emit(k, v):
            if len(v) != n or not np.isfinite(v).all():
                raise ValueError(k)
            self.out.setdefault(k, []).append(v)

        # No labels, public price scores, IDs or alternative sources enter the fitted maps.
        for key in SOURCES:
            emit("scores_" + key, apply_probe(x[key], self.weights["w_" + key]))
            emit("cos_" + key, cosine(self.bank[key], x[key], ids))
        # Other readouts and truth enter the audit side only after predictions exist.
        for k in ("unpack", "decoded"):
            emit("fact_" + k, order(scores[k]))
        emit("truth", order(q[:, :, 1:3]))
        emit("drift", np.sign(x["summary"][:, 0]).astype("i1"))

    def finish(self, folder):
        if (
            checksum(self.panel.candidates.astype("<i8"))
            != self.panel.design["external"]["ids"]
        ):
            raise ValueError("candidate order changed")
        if self.at != len(self.panel.rows["development"]):
            raise ValueError("missing queries")
        a = {k: np.concatenate(v) for k, v in self.out.items()}
        match = self.panel.design["external"]
        if (
            checksum(a["truth"]) != match["query_truth"]
            or checksum(self.labels) != match["gallery_truth"]
        ):
            raise ValueError("label order drift")
        archive(
            folder / "external.npz",
            gallery_truth=self.labels,
            candidates=self.panel.candidates,
            distance=self.panel.nuisance_distance,
            **a,
        )


def paired(values, groups, blocks):
    """Equal weight per cell and whole-block paired intervals for continuous outcomes."""
    keys = list(values)
    y = np.column_stack(list(values.values())).astype("f8")
    if not (groups.sum(1) <= 1).all() or not np.isfinite(y[groups.any(1)]).all():
        raise ValueError("invalid scoring support")
    _, ix = np.unique(blocks, return_inverse=True)
    n = int(ix.max()) + 1
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    draw = rng.multinomial(n, np.full(n, 1 / n), size=CFG["draws"])
    result = dict(
        n=groups.sum(0).tolist(), effective=[], rates={}, cells=[], difference={}
    )
    if not groups.any(0).all():
        return result
    samples = []
    for g in groups.T:
        total = np.bincount(ix[g], minlength=n)
        result["effective"].append(float(g.sum() ** 2 / (total @ total)))
        result["cells"].append(dict(zip(keys, y[g].mean(0).tolist())))
        sums = np.zeros((n, len(keys)))
        np.add.at(sums, ix[g], y[g])
        den = draw @ total
        if not (den > 0).all():
            return result
        samples.append((draw @ sums) / den[:, None])
    mean = np.mean([y[g].mean(0) for g in groups.T], axis=0)
    result["rates"] = dict(zip(keys, mean.tolist()))
    rates = np.mean(samples, axis=0)
    idx = keys.index("content")
    for j, k in enumerate(keys):
        if j != idx:
            result["difference"][k] = dict(
                delta=float(mean[idx] - mean[j]),
                ci=np.quantile(rates[:, idx] - rates[:, j], [0.025, 0.975]).tolist(),
            )
    return result


def verdict(r, keys):
    if not r["rates"] or min(r["effective"]) < CFG["effective"] or min(r["n"]) < 50:
        return "unqualified"

    def lower(k):
        return r["difference"][k]["ci"][0]

    if lower("chance") <= 0:
        return "not_established"
    return "incremental" if all(lower(k) > 0 for k in keys) else "signal_only"


def assess(root, shared):
    """Predictions are complete and persisted before order labels are compared."""
    a = load_npz(root / "native" / "external.npz")
    b = load_npz(root / "native" / "predictions.npz")
    ref = load_npz(shared / "references.npz")
    blocks = ref["blocks"]
    t = a["truth"]
    bank_y = a["gallery_truth"][a["candidates"]]
    valid = (bank_y > 0).any(1) & (bank_y < 0).any(1)
    groups = cells(a["drift"], t) & valid[:, None]
    head = {k: np.sign(a["scores_" + k][:, 0]) == t for k in SOURCES}
    head.update(
        shuffled=np.sign(a["scores_content"][:, 1]) == t,
        trend=a["drift"] == t,
        unpack=a["fact_unpack"] == t,
        decoded=a["fact_decoded"] == t,
    )
    geo = {k: auc(a["cos_" + k], t, bank_y) for k in SOURCES}
    geo["distance"] = auc(-a["distance"], t, bank_y)
    head["chance"] = geo["chance"] = np.full(len(t), 0.5)
    third = paired(head, groups, blocks)
    # Record the broader domain separately. The shared subset is primary.
    third["all_unique_nonflat"] = paired(head, cells(a["drift"], t), blocks)
    fourth = paired(geo, groups, blocks)
    checks = ["initial", "raw", "close", "summary"]
    third["status"] = verdict(third, checks + ["shuffled"])
    fourth["status"] = verdict(fourth, checks + ["distance"])
    # Secondary, identical natural four-question comparisons from layer two.
    ctx = {}
    for j, name in enumerate(["high", "low"]):
        truth = ref["grid_oracle"][:, 0, :, :, j]
        keep = (truth != 0).all((1, 2)) & (np.abs(truth.sum((1, 2))) == 2)
        scores = {k: cross(a["scores_" + k][:, 2:])[:, :, :, j] for k in SOURCES}
        for k in ("unpack", "decoded"):
            scores[k] = b["grid_" + k][:, 0, :, :, j]
        for k in ("body", "close"):
            scores["plain_" + k] = ref["grid_" + k][:, 0, :, :, j]
        hits = {k: (v == truth).all((1, 2)) for k, v in scores.items()}
        ctx[name] = paired(hits, keep[:, None], blocks)
    return dict(independent=third, geometry=fourth, intervals=ctx)


def consensus(results):
    def combine(k):
        a = [results[i]["external"][k]["status"] for i in CFG["primary"]]
        if "unqualified" in a:
            return "unqualified"
        if all(v == "incremental" for v in a):
            return "incremental"
        if all(v in ("incremental", "signal_only") for v in a):
            return "signal_only"
        return "not_established"

    return {k: combine(k) for k in ("independent", "geometry")}
