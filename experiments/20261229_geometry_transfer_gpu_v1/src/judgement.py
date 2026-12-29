"""Only called after persistence and verification of all blind scores."""

import numpy as np
from .geometry import BASES, NETWORKS, facts, match, unit, rank, LEFT, RIGHT
from .identity import CFG
from .scoring import support, summary


class Sampling:
    """Resample query time blocks, never individual candidate pairs."""

    def __init__(self, group, product):
        self.group = np.unique(group, return_inverse=True)[1]
        self.counts = np.bincount(self.group)
        self.prod = np.unique(product, return_inverse=True)[1]
        k = len(self.counts)
        draws = np.random.default_rng(190).multinomial(
            k, np.full(k, 1 / k), CFG["draws"]
        )
        self.weights = draws / (draws @ self.counts)[:, None]

    def stats(self, x, alpha=0.05):
        assert x.shape == self.group.shape and np.isfinite(x).all()
        t = np.bincount(self.group, weights=x)
        lo, hi = np.quantile(self.weights @ t, [alpha, 1 - alpha])
        leaves = (
            (t.sum() - t) / (len(x) - self.counts)
            if len(t) > 1
            else x.mean(keepdims=True)
        )
        product = np.bincount(self.prod, weights=x) / np.bincount(self.prod)
        return dict(
            mean=float(x.mean()),
            by_product=float(product.mean()),
            lower=float(lo),
            upper=float(hi),
            omit_min=float(leaves.min()),
            omit_max=float(leaves.max()),
        )


def answer_book(early, w, control, expected_ids, expected_group):
    ids = control["ids"]
    group = control["group"]
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(group, expected_group)
    n = len(w)
    truth = {}
    positive = []
    log = np.log(np.concatenate((early.price, w.price))) * 1e4
    for key, x in facts(log):
        truth[key] = rank(match(x, ids, cosine=False))
        positive.append(unit(np.column_stack([x, np.all(x == 0, axis=1)])))
    oracle = rank(match(np.concatenate(positive, axis=1), ids, cosine=True))
    fixed = {key: rank(control[key]) for key in BASES}
    fixed["random"] = rank(
        np.random.default_rng(191).permuted(
            np.broadcast_to(np.arange(8), ids.shape), axis=1
        )
    )
    assert len(truth) == 9
    votes = np.stack(list(truth.values()))
    y = votes.mean(0)
    ceiling = 0.5 + 0.5 * np.abs(y)
    sampling = Sampling(group, w.product)
    # The helper has direct access to all nine facts. It cannot win the comparison.
    headroom = {}
    helper = {}
    changed = {}
    for key, r in fixed.items():
        s = 0.5 + 0.5 * y * r
        headroom[key] = float((ceiling - s).mean())
        helper[key] = sampling.stats((0.5 + 0.5 * y * oracle - s).mean(1))
        changed[key] = sampling.stats((0.5 * y * (r - fixed["price"])).mean(1))
    available = {k: float((t != 0).mean()) for k, t in truth.items()}
    direction = np.sign(log[:, -1, 3] - log[:, 0, 0])
    path = log[-n:, :, 3]
    start = log[-n:, 0, 0]
    near = np.abs(path[:, -1] - start) <= 0.10 * np.abs(
        np.diff(path, prepend=start[:, None], axis=1)
    ).sum(1)
    same = direction[ids] == direction[-n:, None]
    # These masks never enter the model or the sampling of candidates.
    masks = {
        "outside_gallery": w.held[:, None],
        "small_net": near[:, None],
        "same_direction_small_net": near[:, None] & same[:, LEFT] & same[:, RIGHT],
    }
    checks = dict(
        products=len(np.unique(w.product)) >= 20,
        blocks=support(group) >= 16,
        coverage=min(available.values()) >= 0.5,
        resolution=min(headroom.values()) >= 0.02,
        positive=min(v["lower"] for v in helper.values()) > 0,
        changes=any(
            changed[k]["lower"] > 0 or changed[k]["upper"] < 0 for k in BASES[1:]
        ),
    )
    report = dict(
        queries=n,
        pairs=int(y.size),
        effective_blocks=support(group),
        products=len(set(w.product)),
        available=available,
        conflict=float(((votes.max(0) > 0) & (votes.min(0) < 0)).mean()),
        upper_bound=sampling.stats(ceiling.mean(1)),
        headroom=headroom,
        known_answer_advantage=helper,
        untrained_changes=changed,
        checks=checks,
        passed=all(checks.values()),
    )
    book = (truth, y, {**fixed, "known_answer": oracle}, sampling, masks)
    return book, report, dict(**truth, known_answer=oracle, **masks)


def joints(r, b, y):
    # A pair whose gold answer is tied contributes zero gain to any method.
    value = (r - b) * y / 2
    up = float(np.maximum(value, 0).mean())
    down = float(np.maximum(-value, 0).mean())
    assert abs((up - down) - value.mean()) < 1e-12
    return dict(
        changed=float((r != b).mean()),
        added=up,
        lost=down,
        net=up - down,
        to_tie=float(((r == 0) & (b != 0)).mean()),
        from_tie=float(((b == 0) & (r != 0)).mean()),
    )


def group_results(orders, y, masks, sampling):
    part = {}
    for name, m in masks.items():
        sel = np.broadcast_to(m, y.shape)
        count = sel.sum(1)
        idx = count > 0
        b = sampling.group[idx]
        p = sampling.prod[idx]
        sufficient = len(p) > 0 and support(b) >= 16 and len(np.unique(p)) >= 6
        scores = {}
        if sufficient:
            for key, r in orders.items():
                scores[key] = float(
                    0.5 + 0.5 * ((r * y * sel).sum(1)[idx] / count[idx]).mean()
                )
        part[name] = dict(
            queries=int(idx.sum()),
            pairs=int(sel.sum()),
            effective_blocks=support(b),
            products=len(np.unique(p)),
            sufficient=bool(sufficient),
            scores=scores,
        )
    return part


def direct(book, measurements, qualified):
    truth, y, fixed, sampling, masks = book
    orders = {**fixed, **{n: rank(measurements["sim_" + n]) for n in NETWORKS}}
    assert all(x.shape == y.shape for x in orders.values())
    per = {k: 0.5 + 0.5 * (r * y).mean(1) for k, r in orders.items()}
    sensitivity = {}
    for label in NETWORKS:
        sims = measurements["sim_" + label]
        close = np.abs(sims[:, LEFT] - sims[:, RIGHT]) <= 4 * CFG["fp32_relative"]
        budget = np.abs(y) * close
        sensitivity[label] = dict(
            close_fraction=float(close.mean()), max_score_change=float(budget.mean())
        )
    by_cell = {}
    for q, t in truth.items():
        cell = {k: float(0.5 + 0.5 * (r * t).mean()) for k, r in orders.items()}
        best = max((*BASES, "initial"), key=cell.get)
        by_cell[q] = dict(
            scores=cell,
            strongest_control=best,
            vs_best=cell["trained"] - cell[best],
            vs_initial=joints(orders["trained"], orders["initial"], t),
            vs_price=joints(orders["trained"], orders["price"], t),
        )
    # All predeclared controls separately. No selection by largest observed gain.
    alpha = 0.05 / (2 * 8)

    def compare(k, b):
        result = sampling.stats(per[k] - per[b], alpha)
        return dict(
            **result,
            credit=joints(orders[k], orders[b], y),
            direction_stable=result["by_product"] > 0 and result["omit_min"] > 0,
        )

    contrasts = {name: compare("trained", name) for name in ("initial", *BASES)}
    assert len(contrasts) == 8
    hidden = {name: compare("hidden", name) for name in ("hidden_initial", *BASES)}
    post = per["trained"] - per["hidden"]
    pre = per["initial"] - per["hidden_initial"]
    writing = dict(
        final=sampling.stats(post),
        initial=sampling.stats(pre),
        difference=sampling.stats(post - pre),
    )

    def passed(d):
        return qualified and all(
            v["mean"] >= 0.02 and v["lower"] > 0 for v in d.values()
        )

    outcome = (
        "insufficient_instrument"
        if not qualified
        else (
            "gain"
            if passed(contrasts)
            else "below_margin_for_at_least_one_control"
            if any(r["upper"] < 0.02 for r in contrasts.values())
            else "unresolved"
        )
    )
    return dict(
        scores={k: sampling.stats(v) for k, v in per.items()},
        cells=by_cell,
        contrasts=contrasts,
        alpha=alpha,
        roundoff_stress=sensitivity,
        ties={k: float((x == 0).mean()) for k, x in orders.items()},
        subgroups=group_results(orders, y, masks, sampling),
        hidden=hidden,
        write=writing,
        passed=passed(contrasts),
        hidden_screen=passed(hidden),
        outcome=outcome,
        stable=all(v["direction_stable"] for v in contrasts.values()),
    )


def unsigned(raw):
    out = {}
    for phase in ("source", "later"):
        pair = {}
        for k in ("trained", "zero"):
            v = raw[phase + "_" + k + "_layers"]
            a, b = np.split(2 * v[:, :, 4], 2)
            pair[k] = a - b
        out[phase + "_ratio_contrast"] = {
            k: [summary(row) for row in t.T]
            for k, t in {**pair, "gain": pair["trained"] - pair["zero"]}.items()
        }
    for stage in ("hidden", "content"):
        a, b = [raw[k + "_axes_" + stage] for k in ("trained", "zero")]
        out[stage] = dict(gain=summary(a[:, 4] - b[:, 4]))
        for name, x in zip(("trained", "initial"), (a, b), strict=True):
            out[stage][name] = {
                key: summary(v)
                for key, v in zip(
                    (
                        "switch_switch",
                        "switch_null",
                        "null_switch",
                        "null_null",
                        "contrast",
                        "donors",
                    ),
                    x.T,
                    strict=True,
                )
            }
    for name in ("trained", "zero"):
        vals = raw[name + "_margins"]
        mask = raw["later_" + name + "_layers"][:, -1, 6] > 0
        out[name + "_margins"] = {}
        for label, ids in zip(
            ("switch", "null"), np.split(np.arange(len(vals)), 2), strict=True
        ):
            t = vals[ids]
            out[name + "_margins"][label] = dict(
                projection=summary(np.abs(t[:, 4])),
                alignment_resolved=summary(np.where(mask[ids], t[:, 5], np.nan)),
                zero_candidates=int((t[:, 6] == 0).sum()),
            )
    return out


def conclusion(study, arms):
    main = [arms[k]["direct"] for k in ("873-A", "874-A")]
    if not study["passed"]:
        return "insufficient_instrument"
    if all(a["passed"] for a in main):
        robust = all(
            a["stable"]
            and all(
                part["sufficient"]
                and all(
                    part["scores"]["trained"] > part["scores"][k]
                    for k in (*BASES, "initial")
                )
                for part in a["subgroups"].values()
            )
            for a in main
        )
        return (
            "replicated_average_gain_with_subgroup_support"
            if robust
            else "average_gain_only"
        )
    return "no_replicated_average_claim"
