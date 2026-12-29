"""Score every answer. Masks and counts never enter training, selection or normalization."""

import numpy as np
import torch

from .identity import CFG
from .questions import answer, compose, margins, masks, read_fit, summary
from .train import HEADS, cpu, predict


def subsets(panel, w, t):
    starts = np.asarray([j for _, _, j in panel.rows["dev"]])
    moment = panel.tape[starts[:, None] + np.arange(512), 0]
    assert (np.diff(moment, axis=1) > 0).all()
    # Every full window spans a break. Split on the last 96 bars, plus day-long gaps anywhere.
    inside = (np.diff(moment[:, -96:], axis=1) > 1).any(1)
    rare = (t > 0).sum((1, 2, 3))
    return dict(
        **masks(w),
        late_break=inside,
        late_continuous=~inside,
        long_break=(np.diff(moment, axis=1) > 1440).any(1),
        sparse_inside=(rare >= 1) & (rare <= 12),
        sparse_outside=((t < 0).sum((1, 2, 3)) <= 12),
    )


def breakdown(rows, groups):
    return {
        "all": summary(rows, True),
        **{k: summary(rows[v], True) for k, v in groups.items()},
    }


def solve(x, y, parts):
    # Each target has an independent right-hand side in the same linear system.
    coeff, info = read_fit(x, torch.cat((y.double(), parts.double()), 1))
    return cpu(coeff), info


def linear(coeff, x):
    p = answer(x, [v.to(x.device) for v in coeff]).cpu().numpy()
    return {
        "ridge": p[:, :192],
        "endpoints": compose(p[:, 192:].reshape(len(p), 3, 24)).reshape(len(p), 192),
    }


def match_prior(rows, prior):
    # Per-window counts, not just a pooled average. Allow only FP round-off.
    if not np.allclose(rows[:, :, :8], prior[:, :, 4:12], rtol=0, atol=1e-12):
        raise ValueError("Cannot replicate sealed per-window decisions")
    return float(np.abs(rows[:, :, :8] - prior[:, :, 4:12]).max())


def old_rows(archive, name, w):
    with np.load(archive, allow_pickle=False) as a:
        np.testing.assert_array_equal(a["blocks"], w.blocks)
        np.testing.assert_array_equal(a["products"], w.product)
        return a[name]


def learning(snapshots, state, x, test, fit_board, dev_board, groups):
    curves = {}
    finals = {}
    for i, pairs in snapshots.items():
        curves[i] = {}
        for name in HEADS:
            r = {}
            for split, values, board in [
                ("fit", x, fit_board),
                ("dev", test, dev_board),
            ]:
                z = predict(pairs[name], state["moments"], values, name).cpu().numpy()
                truth = board.t.reshape(z.shape)
                rows = board.stats(z)
                error = (
                    np.logaddexp(0, z.astype(float)) - z * ((truth + 1) * 0.5)
                ).mean(1)
                d = dict(bce=float(error.mean()), summary=summary(rows))
                if split == "dev":
                    d.update(
                        {
                            k: dict(
                                **summary(rows[groups[k]]),
                                bce=float(error[groups[k]].mean()),
                            )
                            for k in ("seen", "held")
                        }
                    )
                    if i == state["steps"]:
                        finals[name] = (rows, z)
                r[split] = d
            curves[i][name] = r
    return curves, finals


def late_curve(record, head, group):
    # This is a descriptive flag, never an early-stopping criterion.
    a, b = (record["curves"][str(i)][head] for i in CFG["curve"][-2:])
    fit_delta = b["fit"]["bce"] - a["fit"]["bce"]
    dev_delta = b["dev"][group]["bce"] - a["dev"][group]["bce"]
    return dict(
        fit_bce_change=fit_delta,
        dev_bce_change=dev_delta,
        fit_improving_dev_worsening=fit_delta < 0 and dev_delta > 0,
    )


def gaps(results):
    # Final step only. Report all repeats and endpoint changes. Not a success gate.
    table = {}
    for name, rows in results.items():
        table[name] = {}
        for head in HEADS:
            for group in ["seen", "held"]:

                def gap(r):
                    v = r["curves"][str(CFG["epochs"])][head]
                    return v["fit"]["summary"]["four"] - v["dev"][group]["four"]

                seq = [
                    [gap(row) for row in rows if row["size"] == n]
                    for n in CFG["read_sizes"]
                ]
                assert list(map(len, seq)) == [3, 3, 1]
                means = np.array([np.mean(g) for g in seq])
                table[name][head + "-" + group] = dict(
                    fit_minus_dev=seq,
                    means=means.tolist(),
                    shrinking_positive_gap=bool(means[0] > means[1] > means[2] >= 0),
                    late_curve={
                        r["identity"]["job"]: late_curve(r, head, group) for r in rows
                    },
                )
    return table


def recovery(net, w, records, params, previous, board):
    from .prices import compare, original_prices, round_trip

    base = original_prices(net, records)
    p, rel, saved = round_trip(net, records, params)
    chk = compare(p, base, w.price, w.tick)
    if not chk["passed"] or not previous["passed"]:
        raise ValueError("price drift")
    for k in ("original", "reloaded"):
        ref = previous[k]["full"]
        for m, tol in [("joint", 1e-5), ("tick", 1e-5), ("mae", 0.001)]:
            if abs(chk[k]["full"][m] - ref[m]) > tol:
                raise ValueError("previous price mismatch")
    # Integer grid only for contracts whose observed OHLC really lie on it.
    valid = w.tick > 0
    tick = np.where(valid, w.tick, 1)[:, None, None]
    decoded = {}
    for key, values in [("original", base), ("trained", p)]:
        decoded[key] = board.stats(margins(values))
        decoded[key + "_grid"] = board.stats(margins(np.rint(values / tick)))
    return dict(
        check=chk,
        relative=rel,
        grid_n=int(valid.sum()),
        diagnostic={
            k: summary(rows[valid] if k.endswith("_grid") else rows, True)
            for k, rows in decoded.items()
        },
    ), saved
