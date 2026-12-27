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
from . import blind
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
    # Do not wait for the full study to discover an unsupported cross-product comparison.
    for prod, sign in set(zip(s[live], np.sign(b[live, 0]))):
        pool_mask = (p != prod) & (np.sign(a[:, 0]) == sign)
        if not ((u[pool_mask] > 0).any() and (u[pool_mask] < 0).any()):
            raise ValueError("missing unfiltered cross-product contrast")
    report["folds"] = []
    calibration = cells(a[:, 0], u)
    for k, sub, val in blind.folds(panel.fit_clock):
        counts = calibration[sub].sum(0)
        if not (counts > 0).all():
            raise ValueError("insufficient fold support")
        report["folds"].append([k, int(sub.sum()), int(val.sum()), counts.tolist()])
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
    x.update(blind.unordered(q))
    guarded = {}
    for key in blind.ALL:
        w, summary, oof = blind.fit(
            x[key], y, x["summary"][:, 0], x["raw"], panel.fit_clock
        )
        if key in SOURCES:
            np.testing.assert_allclose(
                w[:, 0], out["w_" + key][:, 0], atol=1e-9, rtol=1e-7
            )
            np.testing.assert_allclose(
                w[:, 3:11], out["w_" + key][:, 2:], atol=1e-9, rtol=1e-7
            )
        out["cap_" + key] = w
        out["oof_" + key] = oof
        guarded[key] = summary
    out["forecast_ids"] = np.array([row[2] for row in panel.fit_rows])
    out["clock"] = panel.fit_clock
    out["oof_truth"] = y
    out["oof_drift"] = x["summary"][:, 0]
    out["oof_levels"] = price_levels
    path = folder / "external.npz"
    with atomic(path) as p:
        with p.open("wb") as f:
            np.savez(f, **out)
    reread = load_npz(path)
    for key, a in out.items():
        np.testing.assert_array_equal(reread[key], a)
    return dict(
        fits=stats,
        guarded=guarded,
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
        gallery.update(blind.unordered(r))
        self.r_prod = np.asarray([row[0] for row in panel.fit_rows])
        self.r_fraction = gallery["endpoints"][:, 0].copy()
        self.r_sign = np.sign(gallery["summary"][:, 0])
        self.q_prod = np.asarray([row[0] for row in panel.rows["development"]])
        self.labels = order(r[:, :, 1:3])
        gallery.update(content=weights.pop("content"), initial=weights.pop("initial"))
        self.bank = {k: unit(gallery[k]) for k in blind.ALL}
        self.weights = {
            k: v for k, v in weights.items() if k.startswith(("w_", "cap_"))
        }

    def add(self, sl, z, zero, q, scores):
        if sl.start != self.at or len(q) != len(z) or len(q) != len(zero):
            raise ValueError("misaligned query")
        n = len(z)
        # Full-library scores exist BEFORE even consulting the product/price screen.
        x = dict(content=payload(z), initial=payload(zero))
        all_sim = {k: blind.all_cosine(x[k], self.bank[k]) for k in x}
        x.update(quotes(q))
        x.update(blind.unordered(q))
        for k in blind.ALL:
            if k not in all_sim:
                all_sim[k] = blind.all_cosine(x[k], self.bank[k])
        ids = self.panel.candidates[self.at : self.at + n]
        self.at += n

        def emit(k, v):
            if len(v) != n or not np.isfinite(v).all():
                raise ValueError(k)
            self.out.setdefault(k, []).append(v)

        # No labels, public price scores, IDs or alternative sources enter the fitted maps.
        for key in SOURCES:
            emit("scores_" + key, apply_probe(x[key], self.weights["w_" + key]))
            emit("cos_" + key, cosine(self.bank[key], x[key], ids))
        for key in blind.ALL:
            emit("bounded_" + key, blind.probe(x[key], self.weights["cap_" + key]))
        # Only score already computed similarities. The query sign is unknown to rank_probability.
        same = (np.sign(x["summary"][:, :1]) == self.r_sign[None]) & (
            self.q_prod[sl, None] != self.r_prod[None]
        )
        for key in blind.ALL:
            emit("full_" + key, blind.rank_probability(all_sim[key], self.labels))
            emit(
                "cross_" + key, blind.rank_probability(all_sim[key], self.labels, same)
            )
        ratio = -np.abs(x["endpoints"][:, 0:1] - self.r_fraction[None])
        emit("full_fraction", blind.rank_probability(ratio, self.labels))
        emit("cross_fraction", blind.rank_probability(ratio, self.labels, same))
        emit("short_fraction", np.take_along_axis(ratio, ids, axis=1))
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


def assess(root, shared, audit=None):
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
    orig = dict(independent=third, geometry=fourth, intervals=ctx)
    if audit is not None:
        orig["robust"] = controls(a, ref, blocks, groups, audit)
    return orig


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


def guarded_verdict(r, keys):
    old = verdict(r, keys)
    if old == "unqualified":
        return old
    # Do not interpret floating point cancellation as a positive margin.
    if r["difference"]["chance"]["ci"][0] <= 1e-12:
        return "not_established"
    return (
        "incremental"
        if all(r["difference"][k]["ci"][0] > 1e-12 for k in keys)
        else "signal_only"
    )


def controls(a, ref, blocks, selected, audit):
    """Strict supplemental criteria, never substitute for any v3 status."""
    t = a["truth"]
    groups = cells(a["drift"], t)
    robust = {}
    others = [k for k in blind.ALL if k != "content"]
    for role, column in (("original", 0), ("bounded", 1)):
        hit = {k: np.sign(a["bounded_" + k][:, column]) == t for k in blind.ALL}
        if role == "bounded":
            hit["shuffled"] = np.sign(a["bounded_content"][:, 2]) == t
        else:
            hit["shuffled"] = np.sign(a["scores_content"][:, 1]) == t
        hit["chance"] = np.full(len(t), 0.5)
        r = paired(hit, groups, blocks)
        r["status"] = guarded_verdict(r, others + ["shuffled"])
        r["fit_to_development"] = {}
        for k in blind.ALL:
            fit = audit[k]
            dev = r["rates"].get(k)
            fit_rate = fit["in_sample"][column]
            oof = fit["out_of_fold"][column]
            r["fit_to_development"][k] = dict(
                fit=fit_rate,
                oof=oof,
                dev=dev,
                fit_minus_oof=fit_rate - oof,
                fit_minus_dev=None if dev is None else fit_rate - dev,
            )
        robust[role] = r
    robust["bounded"]["oof_above_chance"] = bool(
        audit["content"]["out_of_fold"][1] > 0.5
    )
    bank = a["gallery_truth"][a["candidates"]]
    prior = auc(a["cos_content"], t, bank)
    robust["restricted_check"] = paired(
        dict(
            content=prior,
            fraction=auc(a["short_fraction"], t, bank),
            distance=auc(-a["distance"], t, bank),
        ),
        selected,
        blocks,
    )
    for prefix in ("full", "cross"):
        wins = {}
        for key in (*blind.ALL, "fraction"):
            scores = a[prefix + "_" + key]
            if not ((scores[groups.any(1)] >= 0) & (scores[groups.any(1)] <= 1)).all():
                raise ValueError("both signs required for every eligible query")
            wins[key] = np.where(t > 0, scores, 1 - scores)
        wins["chance"] = np.full(len(t), 0.5)
        r = paired(wins, groups, blocks)
        r["status"] = guarded_verdict(r, others + ["fraction"])
        r["on_original_pool_queries"] = paired(wins, selected, blocks)
        robust[prefix] = r
    robust["intervals"] = {}
    for j, name in enumerate(["high", "low"]):
        truth = ref["grid_oracle"][:, 0, :, :, j]
        keep = (truth != 0).all((1, 2)) & (np.abs(truth.sum((1, 2))) == 2)
        hits = {
            k: (cross(a["bounded_" + k][:, 11:19])[:, :, :, j] == truth).all((1, 2))
            for k in blind.ALL
        }
        robust["intervals"][name] = paired(hits, keep[:, None], blocks)
    return robust


def robust_consensus(results):
    checks = [results[k]["external"]["robust"] for k in CFG["primary"]]

    def both(keys):
        votes = [r[k]["status"] for k in keys for r in checks]
        if "unqualified" in votes:
            return "unqualified"
        if not all(v == "incremental" for v in votes):
            return "not_established"
        return "incremental"

    independent = both(["original", "bounded"])
    if independent == "incremental" and not all(
        r["bounded"]["oof_above_chance"] for r in checks
    ):
        independent = "calibration_unstable"
    return dict(
        independent=independent,
        geometry=both(["full", "cross"]),
        geometry_all=both(["full"]),
        production=False,
    )
