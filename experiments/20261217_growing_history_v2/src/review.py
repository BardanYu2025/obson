"""Auxiliary repair and paired summaries only. No optimizer, model or updated weights."""

import json
from pathlib import Path
import numpy as np
from .binding import ROOT, sha, verify
from .probes import (
    reference,
    observations,
    stats,
    AT,
    INTERIOR,
    challenge,
    fixed48,
    window,
    fact,
    ask,
)


def check_addresses(x):
    original = ask(*fact(x), AT)
    for j in range(65):
        a, _ = window(x, j, "right")
        b, _ = window(x, j, "left")
        assert np.array_equal(a.numpy(), b.numpy())
        for layout in ("left", "right", "fixed"):
            w, i = window(x, j, layout)
            pos = i - (512 - len(w[0]) if layout == "right" else 0)
            origin = j if j == 0 or layout == "fixed" else 64
            assert np.array_equal(pos + origin, AT)
            local = ask(*fact(w), pos)
            for k in ("turn", "move", "size"):
                if not np.array_equal(local[k], original[k]):
                    raise AssertionError((k, layout, j))


def controls(x, layout):
    cf = challenge(x)
    rows = []
    for j in (32, 33):
        p = fixed48(cf, j, layout)["turn"]
        pos = np.arange(len(cf)) % len(x) % len(AT)
        rows.append(p[np.arange(len(cf)), pos].reshape(2, len(x)).T)
    return np.stack(rows, 1)


def measurements(y, answer, cf):
    a = answer[:, INTERIOR]
    b = answer[:, INTERIOR + 1]
    t = y[:, None, :]
    hits = 0
    null = 0
    for k in (-1, 1):
        p = (a == k) & (b == k)
        truth = t == k
        h = int((p & truth).sum())
        d = len(p)
        denom = int(((a == k) | (b == k)).sum() + truth.sum() * len(INTERIOR))
        avg = (float((p.sum(0) * truth.sum(0)).sum()) - h) / (d - 1)
        hits += h / max(denom, 1)
        null += avg / max(denom, 1)
    # Natural contrasts per independent parent for a paired recheck. No selection.
    passed = (cf == np.array([1, -1])).all((1, 2))
    return dict(
        raw=hits,
        permuted=null,
        excess=hits - null,
        both_natural=int(((a == b) & (a == t) & (t != 0)).sum()),
        opportunities=int((y != 0).sum() * len(INTERIOR)),
        all_four=int(passed.sum()),
        parents=len(y),
    ), passed


def main():
    seal = verify()
    x = observations(119585, 384)
    check_addresses(x)
    target = reference(x)
    out = ROOT / "runs/repair"
    out.mkdir(parents=True, exist_ok=False)
    binding = json.loads((ROOT / "configs/parent.json").read_text())
    p = Path(binding["folder"])
    for name, digest in binding["files"].items():
        if sha(p / name) != digest:
            raise ValueError(name)
    original = json.loads((p / "results.json").read_text())
    if original["release"] != binding["release"]:
        raise ValueError("wrong parent")
    base = np.load(p / "truth.npz")
    fixed = {}
    for k, v in target.items():
        if k.startswith("right_"):
            np.testing.assert_array_equal(v, target[k.replace("right_", "left_")])
        else:
            np.testing.assert_array_equal(v, base[k])
    for k in ("left", "right", "fixed"):
        target[k + "_cf"] = controls(x, k)
        fixed[k] = stats(target, target, k)
        fixed[k].update(
            measurements(target["turn"], target[k + "_turn"], target[k + "_cf"])[0]
        )
    np.savez_compressed(out / "aligned.npz", **target)
    scores = {}
    paired = {}
    for row in original["trials"]:
        seed = str(row["seed"])
        mode = row["mode"]
        data = dict(np.load(p / row["output"]))
        results = {}
        passbits = {}
        for name in [u[:-5] for u in data if u.endswith("_turn")]:
            note, passed = measurements(
                target["turn"], data[name + "_turn"], data[name + "_cf"]
            )
            direct = original["comparisons"][seed][mode][name]
            if (
                abs(note["raw"] - direct["interior"]) > 1.0e-12
                or abs(note["all_four"] / len(x) - direct["counterfactual"]) > 1.0e-12
            ):
                raise ArithmeticError("model outcome discrepancy")
            results[name] = note
            passbits[name] = passed.astype(float)
        scores.setdefault(seed, {})[mode] = results
        if mode == "left":
            rng = np.random.default_rng(4195)
            indices = rng.integers(len(x), size=(5000, len(x)))
            top = passbits["native_live_linear"]
            paired[seed] = {}
            for k in [
                "native_live_direct",
                "native_live_quadratic",
                "native_pca_linear",
            ]:
                delta = top - passbits[k]
                paired[seed][k] = [
                    float(delta.mean()),
                    *np.quantile(delta[indices].mean(1), [0.025, 0.975]).tolist(),
                ]
    report = dict(
        release=seal,
        parent=original["release"],
        fixed=fixed,
        scores=scores,
        exploratory=paired,
        aligned=sha(out / "aligned.npz"),
    )
    (out / "review.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(fixed, paired)


if __name__ == "__main__":
    main()
