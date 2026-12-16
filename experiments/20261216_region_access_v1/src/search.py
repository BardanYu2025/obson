"""Frozen vector search. Labels define examples and scoring, never the distance."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(f):
    return json.loads(f.read_text())


S = read(ROOT / "configs/source.json")
P = read(ROOT / "configs/plan.json")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity():
    meta = read(ROOT / "release.json")
    for k, h in meta["files"].items():
        if sha(ROOT / k) != h:
            raise ValueError(k)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    c = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    if (
        not c
        or git("show", c + ":experiments/" + ROOT.name + "/release.json")
        != (ROOT / "release.json").read_bytes()
    ):
        raise ValueError(c)
    git("merge-base", "--is-ancestor", c, "refs/remotes/origin/codex/babel-next")
    return dict(commit=c, release=sha(ROOT / "release.json"))


def labels(c):
    a = c[:, -128:].astype(np.int64)
    up = 2 * a > (a.max(1) + a.min(1))[:, None]
    entries = up[:, 0].astype(int) + (up[:, 1:] & ~up[:, :-1]).sum(1)
    j = np.arange(1, 129)
    longest = (j - np.maximum.accumulate(j * ~up, axis=1)).max(1)

    def tails(v, low, h):
        return (v >= h).astype(int) - (v <= low).astype(int)

    return dict(
        repeated=tails(entries, P["negative_entries"], P["positive_entries"]),
        sustained=tails(longest, P["negative_duration"], P["positive_duration"]),
        order=np.sign(a.argmin(1) - a.argmax(1)),
    )


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def write(q, bins=64):
    # Write just once per full chart. Offsets are in bars and are NOT inputs.
    a = q.astype(np.float64)
    c = a[:, :, 3]
    scale = np.maximum(1.0, c.std(1, keepdims=True))
    z = (c - c.mean(1, keepdims=True)) / scale
    step = np.diff(z, axis=1, prepend=z[:, :1])
    shape = np.stack(
        [
            z,
            abs(step),
            np.abs(a[:, :, 3] - a[:, :, 0]) / scale,
            (a[:, :, 1] - a[:, :, 2]) / scale,
        ],
        -1,
    )
    return shape.reshape(len(a), bins, -1, 4).mean(2).astype("f2")


def read_region(bank, start, local_scale=True):
    if start not in (0, 128, 256, 384):
        raise ValueError("aligned quarters")
    if bank.dtype != np.float16 or bank.shape[1:] != (64, 4):
        raise ValueError("full FP16 bank")
    region = bank[:, start // 8 : start // 8 + 16].astype(float)
    if local_scale:
        c = region[:, :, 0]
        scale = c.std(1)
        # A flat coarse path gives no local scale. Retain its original scale.
        c -= c.mean(1, keepdims=True)
        region /= np.where(scale > 1e-6, scale, 1.0)[:, None, None]
    return region.reshape(len(region), 64)


def fixed(q, start):
    crop = q[:, start : start + 128]
    bank = write(q)
    return dict(
        whole=bank.reshape(len(q), 256),
        slice=read_region(bank, start, False),
        late=read_region(bank, start),
        local8=write(crop, 16).reshape(len(q), 64),
        local2=write(crop, 64).reshape(len(q), 256),
        wrong=read_region(bank, 384 - start),
    )


def load_split(directory, bars, cal, start):
    states = {}
    for seed in (42, 43):
        name = f"calibration-{seed}.npz" if cal else f"rows-{seed}-1.npz"
        if sha(directory / name) != S["members"][name]["sha256"]:
            raise ValueError(name)
        with np.load(directory / name, allow_pickle=False) as data:
            offset = data["offset"]
            addr = S["addresses"]["calibration1" if cal else "development1"]
            if hashlib.sha256(offset.tobytes()).hexdigest() != addr["offsets"]:
                raise ValueError("offset")
            if seed == 42:
                product = data["product"]
                block = data["block"]
                for key in ["price", "dedicated"]:
                    states[key] = data[key]
            elif not (
                np.array_equal(product, data["product"])
                and np.array_equal(block, data["block"])
            ):
                raise ValueError("pair")
            for key in ["current", "current_zero", "first"]:
                states[key + str(seed)] = data[key]
    prices = bars["x"][offset[:, None] + np.arange(1, 513), :4] * 10000
    if np.max(abs(prices - np.rint(prices))) > 1e-5:
        raise ValueError("prices")
    q = np.rint(prices).astype(np.int64)
    states.update(fixed(q, start))
    return dict(
        x=states,
        product=product,
        block=block,
        y=labels(q[:, start : start + 128, 3]),
        offset=offset,
    )


def similarity(a, b):
    a = a.astype(float)
    b = b.astype(float)
    center = a.mean(0)
    scale = a.std(0, ddof=1)
    scale[scale < 1e-7] = 1
    x = norm((a - center) / scale)
    y = norm((b - center) / scale)
    dot = y @ x.T
    return 0.5 * (dot + dot**2)


def supports(y, rng):
    pools = [np.flatnonzero(y == s) for s in (1, -1)]
    if min(map(len, pools)) < P["per_class"]:
        raise ValueError("few examples")
    return np.array(
        [
            [rng.choice(k, P["per_class"], replace=False) for k in pools]
            for _ in range(P["repeats"])
        ]
    )


def ranks(kernel, draw):
    return np.stack(
        [kernel[:, pos].mean(1) - kernel[:, neg].mean(1) for pos, neg in draw], axis=1
    )


def score(y, z, prod, block):
    # Strictly within-product, within-block AUC. Both directions have equal weight.
    credit = np.zeros((block.max() + 1, z.shape[1]))
    den = np.zeros(len(credit))
    top = []
    for p in np.unique(prod):
        subset = prod == p
        ids = np.flatnonzero(subset)
        if len(ids) < 10:
            raise ValueError("few queries")
        picks = ids[np.argsort(-z[ids], axis=0, kind="stable")[:10]]
        top.append((y[picks] == 1).mean(0))
        for t in np.unique(block[subset]):
            m = subset & (block == t)
            pos = z[m & (y == 1)]
            neg = z[m & (y == -1)]
            if len(pos) * len(neg) == 0:
                continue
            credit[t] += 0.5 + 0.5 * np.sign(pos[:, None, :] - neg[None, :, :]).mean(
                (0, 1)
            )
            den[t] += 1
    return credit, den, np.stack(top).mean(0)


def evaluate(cal, dev):
    products = np.unique(cal["product"])
    assert np.array_equal(products, np.unique(dev["product"]))
    blocks, block = np.unique(dev["block"], return_inverse=True)
    assert len(blocks) == 27
    rng = np.random.default_rng(P["seed"])
    examples = {}
    for k in cal["y"]:
        for f in range(2):
            learn = np.isin(cal["product"], products[f::2])
            examples[k, f] = supports(cal["y"][k][learn], rng)
    results = {}
    weights = np.random.default_rng(P["seed"] + 1).multinomial(
        27, [1 / 27] * 27, size=P["bootstrap"]
    )
    for key, x in cal["x"].items():
        predictions = {k: np.zeros((len(block), P["repeats"])) for k in cal["y"]}
        for f in range(2):
            learn = np.isin(cal["product"], products[f::2])
            test = np.isin(dev["product"], products[1 - f :: 2])
            sim = similarity(x[learn], dev["x"][key][test])
            for k in predictions:
                predictions[k][test] = ranks(sim, examples[k, f])
        for k, z in predictions.items():
            for method, value in [(key, z)] + (
                [("wrong" + key[-2:], np.roll(z, len(z) // 2, axis=0))]
                if key in ("current42", "current43")
                else []
            ):
                credit, den, top = score(dev["y"][k], value, dev["product"], block)
                if np.any(den == 0):
                    raise ValueError("unsupported block")
                auc = credit.sum(0) / den.sum()
                results.setdefault(k, {})[method] = dict(
                    auc=float(auc.mean()),
                    auc_draw_p10_p90=np.quantile(auc, [0.1, 0.9]).tolist(),
                    precision10=float(top.mean()),
                    cells=int(den.sum()),
                    by_block=credit.mean(1).tolist(),
                    den=den.tolist(),
                )
    for k, table in results.items():
        for seed in ("42",):
            v = table["late"]
            v["versus"] = {}
            for name in (
                "whole",
                "slice",
                "local8",
                "local2",
                "wrong",
                "current42",
                "current43",
            ):
                diff = np.array(v["by_block"]) - np.array(table[name]["by_block"])
                boot = (weights @ diff) / (weights @ np.array(v["den"]))
                v["versus"][name] = dict(
                    delta=v["auc"] - table[name]["auc"],
                    ci=np.quantile(boot, [0.025, 0.975]).tolist(),
                )
    return dict(
        tasks=results,
        development={
            k: np.bincount(y + 1, minlength=3).tolist() for k, y in dev["y"].items()
        },
        products=products.tolist(),
        blocks=blocks.tolist(),
        example_hash=hashlib.sha256(
            np.stack(list(examples.values())).tobytes()
        ).hexdigest(),
    )


def main():
    meta = identity()
    directory, cache = map(Path, sys.argv[1:])
    for k, h in S["cache"].items():
        if sha(cache / k) != h:
            raise ValueError(k)
    bars = np.memmap(
        cache / "bars.bin", dtype=[("m", "<i4"), ("x", "<f8", 7)], mode="r"
    )
    data = {}
    for start in (384, 0, 128, 256):
        a = load_split(directory, bars, True, start)
        b = load_split(directory, bars, False, start)
        data[str(start)] = evaluate(a, b)
        print(
            start,
            {
                k: round(data[str(start)]["tasks"]["repeated"][k]["auc"], 4)
                for k in (
                    "current42",
                    "current43",
                    "whole",
                    "slice",
                    "late",
                    "local8",
                    "local2",
                    "wrong",
                )
            },
            flush=True,
        )
    (ROOT / "runs").mkdir(exist_ok=True)
    with (ROOT / "runs/result.json").open("x") as f:
        json.dump(dict(meta=meta, regions=data), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
