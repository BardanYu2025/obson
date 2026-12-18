"""Fixed arithmetic and task availability. No neural execution."""

import json

import numpy as np

from .arithmetic import ROOT, load, sha


def retrieval(a, b):
    # Compare progressions after centering, averaging only visible bars.
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    scores = np.stack([(a * np.roll(b, 2 * i, axis=1)).sum(1) for i in range(8)], 1)
    win = scores == scores.max(1, keepdims=True)
    return win[:, 0] / win.sum(1)


def stats(rows, bars):
    a, b = [bars["x"][rows[:, i, None] + 1 + np.arange(512), :4] for i in (0, 1)]
    if not np.array_equal(
        *[bars["m"][rows[:, i, None] + 1 + np.arange(512)] for i in (0, 1)]
    ):
        raise ValueError("alignment")

    def signal(x):
        o, h, l, c = x.transpose(2, 0, 1)
        return np.log(c / o), np.log(h / l)

    dr, dv = signal(a)
    er, ev = signal(b)

    def reduced(x, offset):
        return x[:, offset::2].reshape(len(x), 16, 16).mean(-1)

    out = {}
    for z, m, n in [("direction", dr, er), ("amplitude", dv, ev)]:
        for label, i in [("same", 0), ("apart", 1)]:
            v = retrieval(reduced(m, 0), reduced(n, i))
            t = np.unique(rows[:, 3])
            blocks = np.array([v[rows[:, 3] == k].mean() for k in t])
            out[z + "_" + label] = {
                "natural": v.mean(),
                "equal_time": blocks.mean(),
                "min_block": blocks.min(),
                "max_block": blocks.max(),
            }
    return out


def market():
    bars, _, _ = load()
    config = json.loads((ROOT / "configs/source.json").read_text())
    panels = ROOT.parents[1] / config["panels"]
    if sha(panels) != config["panels_sha"]:
        raise ValueError("address file")
    with np.load(panels, allow_pickle=False) as p:
        rows = p["training"]
        development = p["opposite"]
        # Only count development addresses. Never read their prices.
        _, sizes = np.unique(development[:, 3], return_counts=True)
        use = {
            "pairs": len(development),
            "products": len(set(development[:, 2])),
            "blocks": len(sizes),
            "effective": float(sizes.sum() ** 2 / (sizes @ sizes)),
        }
        catalog = json.loads(
            (ROOT.parents[1] / config["base"] / "catalog.json").read_text()
        )["runs"]
        starts = [r[4] for r in catalog]
        for side in (0, 1):
            for r in rows:
                idx = int(r[side])
                prod, _contract, period, part, begin, n = catalog[
                    np.searchsorted(starts, idx, side="right") - 1
                ]
                if not (
                    period == 1
                    and part == "train"
                    and prod == p["names"][r[2]]
                    and begin <= idx <= begin + n - 513
                ):
                    raise ValueError("boundary")
        return {
            "train_pairs": len(rows),
            "training_only": stats(rows, bars),
            "development_counts_only": use,
        }


if __name__ == "__main__":
    for name, h in json.loads((ROOT / "release.json").read_text())["files"].items():
        if sha(ROOT / name) != h:
            raise ValueError(name)
    result = market()
    f = ROOT / "runs/market.json"
    f.parent.mkdir(exist_ok=True)
    with f.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result)
