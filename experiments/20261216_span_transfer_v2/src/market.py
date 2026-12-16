"""No weights. Only signed raw quotes, frozen states and closed form linear algebra."""

import argparse
from pathlib import Path
import numpy as np
from .common import SOURCE as S, OUT, sha, verify, save
from .measure import byte_chart, compare, pairmean, questions


def trips(path, r):
    m = path > r[:, None]
    on = m[:, 2:] & m[:, 1:-1] & m[:, :-2]
    return on[:, 0].astype(int) + (on[:, 1:] & ~on[:, :-1]).sum(1)


def audit_edges(c, y, z):
    a, b = c[:, -2], c[:, -1]
    common = c[:, 1:-2]
    old = trips(common, a)
    new = trips(common, b)
    np.testing.assert_array_equal(new - old, y)
    left = trips(c[:, :-2], a) - old
    right = trips(c[:, 1:-1], b) - new
    assert np.isin(np.r_[left, right], [0, 1]).all()
    effect = right - left
    changed = effect != 0
    flipped = np.sign(y) != np.sign(y + effect)
    g = np.where(abs(z) >= 0.5, np.sign(z), 0)
    error = g != np.sign(y)
    unit = abs(y) == 1
    return dict(
        parent=len(y),
        left=int(left.sum()),
        right=int(right.sum()),
        net=int(changed.sum()),
        changed_class=int(flipped.sum()),
        all_error=int(error.sum()),
        errors_with_boundary=int((error & changed).sum()),
        unit_n=int(unit.sum()),
        unit_error=int((unit & error).sum()),
        unit_error_boundary=int((unit & error & changed).sum()),
        movement_with_static_price=int(((a == b) & changed).sum()),
    )


def inputs(directory, bars, seed, p):
    cal = "calibration-" + str(seed) + ".npz"
    dev = f"rows-{seed}-{p}.npz"
    out = []
    for file, part in [(cal, "calibration1"), (dev, "development" + str(p))]:
        if sha(directory / file) != S["members"][file]["sha256"]:
            raise ValueError(file)
        with np.load(directory / file, allow_pickle=False) as raw:
            which = raw["offset"]
            import hashlib

            if (
                hashlib.sha256(which.tobytes()).hexdigest()
                != S["addresses"][part]["offsets"]
            ):
                raise ValueError(part)
            quotes = bars["x"][which[:, None] + np.arange(513), 3]
            integers = np.rint(quotes * 10000)
            if np.max(abs(quotes * 10000 - integers)) > 1e-5:
                raise ValueError("unexpected lattice")
            c = integers.astype("i8")
            chosen = {
                k: raw[k]
                for k in ("current", "first", "current_zero", "price", "dedicated")
            }
            chosen["pairmean"] = pairmean(c[:, 1:])
            assert all(v.shape == (len(c), 256) for v in chosen.values())
            out.append(
                (
                    c,
                    chosen,
                    raw["block"],
                    raw["y"],
                    None if file == cal else raw["current_pred"],
                    raw["other"],
                )
            )
    return out


def evaluate(directory, cache):
    for name, h in S["cache"].items():
        if sha(cache / name) != h:
            raise ValueError(name)
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    result = {}
    for seed in (42, 43):
        for p in (1, 5, 15):
            (x, a, _, _, _, _), (c, b, block, y, z, bridge) = inputs(
                directory, bars, seed, p
            )
            chart, exact = byte_chart(c[:, 1:])
            truth = questions(c[:, 1:], 97)[:, -1]
            # Original order/longest/entries are retained for a numerical tie audit only.
            mismatch = (truth != bridge[:, [1, 2, 0]]).sum(0)
            metric = compare(
                x[:, 1:],
                c[:, 1:],
                a,
                b,
                block,
                "current",
                ["current_zero", "price", "pairmean", "dedicated"] if p == 1 else [],
                chart,
            )
            result[f"{seed}-{p}"] = dict(
                exact_lattice=int(exact.sum()),
                n=len(c),
                stats=metric,
                blocks=int(len(np.unique(block))),
                old_bridge_mismatch=mismatch.tolist(),
                edges=audit_edges(c, y, z),
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("verified_review", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    meta = verify()
    body = evaluate(args.verified_review, args.cache)
    save(
        OUT / "market.json", dict(meta=meta, source_review=S["bundle"], arithmetic=body)
    )
    print("Completed frozen-state arithmetic")


if __name__ == "__main__":
    main()
