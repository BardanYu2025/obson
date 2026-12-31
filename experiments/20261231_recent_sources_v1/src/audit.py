"""Separate sources in one previously observed arithmetic baseline."""

from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import hashlib
import sys
import numpy as np
from base import ROOT, save, sha, ensure, read
from frames import frames
from contrast import PERIODS, panel

READS = {
    "anchor": ("anchor",),
    "clock": ("clock",),
    "scale": ("scale",),
    "unseen": ("anchor", "clock", "scale"),
    "prev": ("prev",),
    "last": ("last",),
    "pooled": ("pool",),
    "shape": ("prev", "last"),
    "recent": ("anchor", "clock", "scale", "prev", "last"),
    "firstbody": ("body",),
    "sign": ("sign",),
    "fixed": ("anchor", "clock", "scale", "slot"),
    "fixed_sign": ("anchor", "clock", "scale", "slot", "sign"),
    "fixed_bag": ("anchor", "clock", "scale", "slot", "pool"),
    "fixed_order": ("anchor", "clock", "scale", "slot", "prev", "last"),
}
TARGETS = ("path", "sequence", "activity")


def split(data):
    # Original 3 x 14 columns, split identically for source + late panels.
    x = data["recent"].reshape(-1, 3, 14)
    for name, i, j in [
        ("anchor", 0, 1),
        ("scale", 1, 2),
        ("clock", 2, 6),
        ("prev", 6, 10),
        ("last", 10, 14),
    ]:
        data[name] = x[:, :, i:j].reshape(len(x), -1)
    times = (data["address"] % 1440) // 5
    slots = np.eye(288, dtype="float32")
    data["slot"] = slots[times[:, 0]] - slots[times[:, 1]]
    return data


def collect(folder, pack):
    flow = defaultdict(Counter)
    counts = defaultdict(Counter)
    stored = defaultdict(list)
    for (panelname, product, contract), g in groupby(
        frames(folder, pack, flow), lambda t: t[:3]
    ):
        rows = list(g)
        ensure(len({row[3] for row in rows}) == len(rows), "overlap")
        for k in PERIODS:
            data = panel(rows, k, counts[f"{panelname}_{k}"])
            if data is not None:
                stored[k, panelname].append(data)
    return stored, flow, counts


def stack(parts):
    return {v: np.concatenate([p[v] for p in parts]) for v in parts[0]}


def indices(data):
    return {
        k: hashlib.sha256(np.ascontiguousarray(data[k]).tobytes()).hexdigest()
        for k in ("product", "address", "hard", "block")
    }


def contrasts(source, test):
    # Slice common low-dimensional moments, not separately stored estimators.
    names = list(READS)
    columns = [
        "anchor",
        "scale",
        "clock",
        "prev",
        "last",
        "slot",
        "pool",
        "sign",
        "body",
    ]

    def design(d):
        return np.column_stack([d[s] for s in columns]).astype(float)

    X = design(source)
    scale = np.sqrt(np.mean(X**2, axis=0))
    scale[scale == 0] = 1
    X /= scale
    y = np.column_stack([source[t] for t in TARGETS]).astype(float)
    g = X.T @ X
    cov = X.T @ y
    del X
    x = design(test) / scale
    sl = np.cumsum([0] + [source[s].shape[1] for s in columns])
    blocks = {s: np.arange(sl[i], sl[i + 1]) for i, s in enumerate(columns)}
    cuts = np.cumsum([source[t].shape[1] for t in TARGETS])[:-1]
    scores = {t: {} for t in TARGETS}
    rank = {}
    for name in names:
        ii = np.concatenate([blocks[v] for v in READS[name]])
        gram = g[np.ix_(ii, ii)]
        # Symmetric pseudoinverse handles exact redundant contrasts.
        inv = np.linalg.pinv(gram, rcond=1e-9, hermitian=True)
        rank[name] = [len(ii), int(round(np.trace(inv @ gram)))]
        expectation = x[:, ii] @ (inv @ cov[ii])
        for t, d in zip(TARGETS, np.split(expectation, cuts, axis=1), strict=True):
            observed = test[t].astype(float)
            err = ((observed - d) ** 2).sum(1)
            # A paired matching is correct if it beats swapping the two hidden
            # paths. A common candidate offset cancels before this comparison.
            vote = np.sign((d * observed).sum(1))
            scores[t][name] = np.stack([err, (vote + 1) / 2], axis=1)
    for t in TARGETS:
        scores[t]["none"] = np.stack(
            [(test[t].astype(float) ** 2).sum(1), np.full(len(x), 0.5)], axis=1
        )
    return scores, rank


def blocked(value, denom, block, product):
    _, idx = np.unique(block, return_inverse=True)
    a, b = [np.bincount(idx, weights=v) for v in (value, denom)]
    if not b.sum() > 0:
        return None
    avg = a.sum() / b.sum()
    # Paired, whole 28-day groups. A descriptive bound, not a market guarantee.
    rng = np.random.default_rng(90102)
    w = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=4096)
    d = w @ b
    if np.any(d <= 0):
        return None
    ratio = (w @ a) / d
    delta = [value[product == p].sum() for p in np.unique(product)]
    return dict(
        gain=avg,
        low=float(np.quantile(ratio, 0.025)),
        high=float(np.quantile(ratio, 0.975)),
        positive_blocks=int((a > 0).sum()),
        products_positive=int(np.sum(np.array(delta) > 0)),
        first=float(a[: len(a) // 2].sum() / max(1.0e-20, b[: len(a) // 2].sum())),
        second=float(a[len(a) // 2 :].sum() / max(1.0e-20, b[len(a) // 2 :].sum())),
    )


def summary(scores, test, mask):
    product = test["product"][mask]
    block = test["block"][mask]
    sample = test["first"][mask]
    opposite = sample.prod(1) < 0
    results = dict(n=len(product), opposite=int(opposite.sum()))
    for t, vals in scores.items():
        nums = {}
        for name, data in vals.items():
            v = data[mask]
            nums[name] = dict(mse=v[:, 0].mean() / test[t].shape[1], win=v[:, 1].mean())
            if opposite.any() and t == "sequence":
                nums[name]["opposite"] = v[opposite, 1].mean()
        comparisons = {}
        for x, y in [
            ("recent", "unseen"),
            ("shape", "none"),
            ("firstbody", "none"),
            ("sign", "none"),
            ("fixed", "none"),
            ("fixed_order", "fixed"),
            ("fixed_order", "fixed_bag"),
            ("fixed_order", "fixed_sign"),
        ]:
            left, right = vals[x][mask], vals[y][mask]
            comparisons[x + "_over_" + y] = dict(
                error=blocked(right[:, 0] - left[:, 0], right[:, 0], block, product),
                win=blocked(
                    left[:, 1] - right[:, 1], np.ones(len(left)), block, product
                ),
            )
        results[t] = dict(scores=nums, comparisons=comparisons)
    return results


def audit(folder, pack, dest):
    prior = read(ROOT / "configs/bridge.json")
    stored, flow, counts = collect(folder, pack)
    source = split(stack(stored.pop((5, "early"))))
    ensure(
        indices(source) == prior["expected"]["early_5"]["identity"],
        "source address change",
    )
    panels = {}
    for kind in ["later", "extra"]:
        expected = prior["expected"][kind + "_5"]
        d = split(stack(stored.pop((5, kind))))
        ensure(indices(d) == expected["identity"], "target address change")
        print("Verified", kind, len(d["address"]), "pairs", flush=True)
        scores, rank = contrasts(source, d)
        item = dict(rank=rank)
        for k, m in [("all", np.ones(len(d["hard"]), bool)), ("complex", d["hard"])]:
            result = summary(scores, d, m)
            for metric in ["mse", "win"]:
                x = result["path"]["scores"]["recent"][metric]
                ensure(abs(x - expected["recent"][k][metric]) < 1e-10, "failed bridge")
            item[k] = result
        panels[kind] = item

    def extra_signal(contrast):
        return all(
            all(
                (a is not None and a["low"] > 0)
                for a in p["all"]["path"]["comparisons"][contrast].values()
            )
            for p in panels.values()
        )

    save(
        dest,
        dict(
            release=sha(ROOT / "release.json"),
            prior=prior["sha256"],
            panels=panels,
            coverage=counts,
            indicative={
                k: extra_signal(k)
                for k in (
                    "shape_over_none",
                    "sign_over_none",
                    "fixed_over_none",
                    "fixed_order_over_fixed",
                    "fixed_order_over_fixed_bag",
                    "fixed_order_over_fixed_sign",
                )
            },
        ),
    )


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
