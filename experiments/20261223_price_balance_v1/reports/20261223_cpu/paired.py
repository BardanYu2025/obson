"""Post-run paired uncertainty and replay summaries. No additional selection or training."""

from pathlib import Path
import json
import numpy as np

root = Path(__file__).parent
read = lambda name: json.loads((root / f"{name}.json").read_text())
keys = ["joint", "far", "recall", "false"]
pricekeys = ["length", *keys, "mae_present"]
arms = ["price", "jac", "jac_guard", "wick", "wick_guard"]
decision = read("decision")


def rates(a):
    # [..., 8 batches, 6 totals]. Use original equal batch average.
    return np.stack(
        [
            a[..., 0] / (192 * 136),
            a[..., 1] / (192 * 36),
            a[..., 2] / a[..., 3],
            a[..., 4] / a[..., 5],
        ],
        -1,
    ).mean(-2)


def summarize(r):
    avg = {k: np.mean([row[k] for row in r["confirm"]]) for k in pricekeys}
    count = np.array(r["counts"])
    np.testing.assert_allclose(
        rates(count.sum(1)), [avg[k] for k in keys], rtol=1e-6, atol=1e-7
    )
    final = {k: r["metrics"]["4608"][k] for k in pricekeys}
    sides = ["shadow", "extra", "confirm"]
    shadow = np.array(
        [[one["by_position"] for one in r["audit"][name]] for name in sides]
    )
    assert shadow.shape == (3, 2, 16)
    curve = list(r["curves"].values())

    def mean(field, wt):
        return np.average(
            [x[field] for x in curve], weights=[x[wt] for x in curve], axis=0
        ).tolist()

    assert (
        sum(x["count"] for x in curve) == 4608
        and sum(x["replays"] for x in curve) == 73
    )
    replay = {k: mean(k, "replays") for k in ("delta_vs_primary", "worse")}
    gradients = {
        k: mean(k, "count")
        for k in (
            "cosines",
            "negative",
            "projected",
            "raw_harm",
            "chosen_harm",
            "avg_fraction_removed",
        )
    }
    return dict(
        check=final,
        replication=avg,
        wick_by_set=shadow.mean(-1).tolist(),
        wick_by_position=shadow.mean(0).tolist(),
        worst=shadow.mean(0).min(),
        order=[r["audit"]["contrast"][n]["pair_order"] for n in ("12", "16")],
        replay=replay,
        gradients=gradients,
        elapsed=r["seconds"],
    )


def bootstrap(base, other):
    # Matched resampling of whole histories within each of the eight independent batches.
    rng = np.random.default_rng(123557)
    c = np.array(base["counts"])
    d = np.array(other["counts"])
    assert c.shape == d.shape == (8, 192, 6)
    assert (c[:, :, [3, 5]] == d[:, :, [3, 5]]).all()
    delta = []
    for _ in range(40):
        ids = rng.integers(192, size=(100, 8, 192))
        block = np.arange(8)[None, :, None]
        delta.append(rates(d[block, ids].sum(2)) - rates(c[block, ids].sum(2)))
    bounds = np.quantile(np.concatenate(delta), [0.025, 0.975], axis=0)
    return dict(zip(keys, bounds.T.tolist()))


def main():
    summary = {}
    for seed in (381, 382):
        tmp = summary[seed] = {}
        a = read(f"price-{seed}")
        for arm in arms:
            r = read(f"{arm}-{seed}")
            assert all(r[k] == a[k] for k in ("steps", "initial", "stream", "signs"))
            row = tmp[arm] = summarize(r)
            if arm != "price":
                row["paired95"] = bootstrap(a, r)
                row["failed"] = [
                    k for k, v in decision["checks"][str(seed)][arm].items() if not v
                ]
    with (root / "paired.json").open("x") as f:
        json.dump(
            dict(
                draws=4000,
                rng=123557,
                independent_unit="synthetic parent within batch",
                selection_changed=False,
                summary=summary,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
