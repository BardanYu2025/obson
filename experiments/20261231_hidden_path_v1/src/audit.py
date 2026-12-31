"""Price-only sample moments. Real neural networks and saved embeddings are not used."""

from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import hashlib
import sys
import numpy as np
from base import ROOT, save, sha, ensure
from frames import frames
from contrast import PERIODS, panel

READS = {
    "recent": ("recent",),
    "bag": ("recent", "bag"),
    "two": ("recent", "bag", "coarse"),
    "shuffle": ("recent", "bag", "permuted"),
    "order": ("recent", "bag", "ordered"),
}
TARGETS = ("path", "activity", "sequence")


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
    columns = ["recent", "bag", "coarse", "ordered", "permuted"]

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


def report(scores, test, select):
    idx = np.flatnonzero(select)
    if not len(idx):
        return {"pairs": 0, "support": False, "pass_screen": False}
    block = test["block"][idx]
    product = test["product"][idx]
    _, n = np.unique(block, return_counts=True)
    effective = float(n.sum() ** 2 / (n @ n))
    products = Counter(product.tolist())
    support = len(idx) >= 1000 and effective >= 16 and len(products) >= 5
    truth = test["first"][idx]
    clear = truth[:, 0] * truth[:, 1] < 0
    out = dict(
        pairs=len(idx),
        blocks=len(n),
        effective=effective,
        products=products,
        support=support,
        opposite=int(clear.sum()),
        same=int((truth.prod(1) > 0).sum()),
        unknown=int((truth.prod(1) == 0).sum()),
        identical_path=int((test["path"][idx] == 0).all(1).sum()),
        avg_max_separation=float(abs(test["path"][idx]).max(1).mean()),
        p50_max_separation=float(np.median(abs(test["path"][idx]).max(1))),
    )
    for t in TARGETS:
        vals = {key: val[idx] for key, val in scores[t].items()}
        table = {}
        for key, data in vals.items():
            table[key] = dict(
                mse=data[:, 0].mean() / test[t].shape[1], win=data[:, 1].mean()
            )
            if t == "sequence" and clear.any():
                table[key]["opposite_win"] = data[clear, 1].mean()
        gaps = {}
        for x, y in [
            ("recent", "none"),
            ("bag", "recent"),
            ("two", "bag"),
            ("order", "bag"),
            ("order", "shuffle"),
            ("order", "two"),
        ]:
            gain = blocked(vals[y][:, 0] - vals[x][:, 0], vals[y][:, 0], block, product)
            win = blocked(
                vals[x][:, 1] - vals[y][:, 1], np.ones(len(idx)), block, product
            )
            gaps[x + "_over_" + y] = dict(error=gain, win=win)
        out[t] = dict(scores=table, comparisons=gaps)
    comps = out["path"]["comparisons"]

    def acceptable(c):
        e, w = c["error"], c["win"]
        return bool(
            e
            and w
            and e["gain"] >= 0.005
            and e["low"] > 0
            and e["first"] > 0
            and e["second"] > 0
            and w["gain"] >= 0.01
            and w["low"] > 0
            and e["products_positive"] > len(products) / 2
        )

    out["pass_screen"] = bool(
        support
        and all(acceptable(comps["order_over_" + k]) for k in ("bag", "shuffle", "two"))
    )
    return out


def examples(d):
    # First occurrence in fixed order. Unclear is never promoted to a turn label.
    idx = np.flatnonzero(d["hard"] & (d["first"].prod(1) < 0))
    if not len(idx):
        return None
    i = idx[0]
    return dict(
        product=str(d["product"][i]),
        clock=d["address"][i].tolist(),
        order=d["first"][i].tolist(),
        opens=d["opening_offset"][i].tolist(),
        widths=d["width"][i].tolist(),
        closes=d["relative_close"][i].tolist(),
        path_difference=d["path"][i].tolist(),
    )


def audit(folder, pack, dest):
    stored, flow, counts = collect(folder, pack)
    panels = {}
    for k in PERIODS:
        source = stack(stored.pop((k, "early")))
        print(k, "early pairs", len(source["path"]), flush=True)
        panels[f"early_{k}"] = dict(pairs=len(source["path"]), indices=indices(source))
        for label in ("later", "extra"):
            test = stack(stored.pop((k, label)))
            ensure(
                max(source["address"].ravel()) < min(test["address"].ravel()),
                "time cut",
            )
            if label == "extra":
                ensure(
                    set(source["product"]).isdisjoint(test["product"]), "product cut"
                )
            scores, rank = contrasts(source, test)
            ans = dict(indices=indices(test), rank=rank, example=examples(test))
            for kind, sel in [
                ("all", np.ones(len(test["hard"]), bool)),
                ("complex", test["hard"]),
            ]:
                ans[kind] = report(scores, test, sel)
            panels[f"{label}_{k}"] = ans
            print(k, label, len(test["path"]), ans["complex"]["pairs"], flush=True)
            del test, scores
        del source
    accepted = all(
        panels[s + "_5"][t]["pass_screen"]
        for s in ("later", "extra")
        for t in ("all", "complex")
    )
    save(
        dest,
        dict(
            release=sha(ROOT / "release.json"),
            flow=flow,
            coverage=counts,
            panels=panels,
            screen=accepted,
        ),
    )


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
