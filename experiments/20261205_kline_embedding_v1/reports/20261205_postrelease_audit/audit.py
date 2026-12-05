"""Read-only price, sampling and synthetic-gradient checks for the frozen release."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import pyarrow.parquet as pq

from src.common import ROOT, digest, read_json
from src.data import minute_queries, panel
from src.dataset import Corpus, snapshot
from src.evaluation import score, slices
from src.train import CFG, REF, TARGETS, panel_fingerprint
from src.training import price_loss


def gradient_example():
    # Valid truth has a peak of +10/-10 ticks, the prediction is the opposite.
    closes = torch.tensor(
        [[100.0, 90.0, 100.0] + [100.0] * 61], dtype=torch.float64, requires_grad=True
    )
    anchor = torch.tensor([100.0], dtype=torch.float64)
    query = torch.empty(1, 64, 10)

    class Decoder:
        def decode(self, state, address):
            logs = (state / anchor[:, None]).log().unsqueeze(-1).expand(-1, -1, 4)
            return logs, state.new_zeros(1, 64, 3)

    truth = torch.full((1, 64, 7), 100.0, dtype=torch.float64)
    truth[0, 1, :4] = 110.0
    valid = torch.arange(64)[None] < 3
    y = dict(
        truth=truth,
        clean=valid,
        tick=torch.ones_like(anchor),
        anchor=anchor,
        wall=torch.arange(64)[None],
    )
    stats = dict(y_mu=torch.zeros(4, 9), y_sd=torch.ones(4, 9), price_scale=0.005)

    def loss(weight):
        return price_loss(
            Decoder(), closes, query, y, dict(stats, class_weights=weight), "delta"
        )

    weights = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    actual = (loss(weights) - loss(weights * 0)) / 0.15
    (gradient,) = torch.autograd.grad(actual, closes)
    v = closes[0, 1:3] - closes[0, :2]
    logp = torch.stack((-v, torch.full_like(v, 0.5), v), -1).log_softmax(-1)
    stable = -logp[0, 2] - logp[1, 0]
    (alternative,) = torch.autograd.grad(stable, closes)
    return dict(
        v1_loss=actual.item(),
        v1_gradient=gradient[0, :3].tolist(),
        analytical_log_loss=stable.item(),
        log_gradient=alternative[0, :3].tolist(),
    )


def distribution(corpus, task):
    groups, cdf = corpus.distribution(0, task)
    shares = defaultdict(float)
    for g, mass in zip(groups, np.diff(np.r_[0.0, cdf])):
        sid, product = g[:2]
        n = g[7 + task]
        if not n or (task == 0 and str(sid) not in TARGETS["ticks"]):
            continue
        early = (
            int(corpus.shard(sid).flags[g[5] : min(65, g[6]), task + 1].sum())
            if g[5] < 65
            else 0
        )
        if n > early:
            shares[product] += mass * (n - early) / n
    total = sum(shares.values())
    return {k: float(v / total) for k, v in sorted(shares.items())}


def raw_quotes(a, raw):
    catalogue = snapshot()["files"]
    for sid in np.unique(a["source"]):
        which = a["source"] == sid
        record = catalogue[int(sid)]
        path = raw / record["path"]
        assert digest(path) == record["sha256"]
        table = pq.read_table(
            path, columns=["datetime_nano", "open", "high", "low", "close"]
        )
        utc = table["datetime_nano"].to_numpy()
        quotes = np.column_stack(
            [table[n].to_numpy() for n in ("open", "high", "low", "close")]
        )
        endpoint = a["endpoint_minute"][which].astype("int64")
        wall = a["wall"][which].astype("int64")
        stamps = (endpoint[:, None] + wall - 480) * 60_000_000_000
        index = np.searchsorted(utc, stamps)
        np.testing.assert_array_equal(utc[index], stamps)
        np.testing.assert_array_equal(quotes[index], a["truth"][which])
        end_stamps = (endpoint - 480) * 60_000_000_000
        end_ix = np.searchsorted(utc, end_stamps)
        np.testing.assert_array_equal(utc[end_ix], end_stamps)
        np.testing.assert_array_equal(quotes[end_ix, 3], a["anchor"][which])
    return len(np.unique(a["source"]))


def reference_report(a, corpus):
    tick, wall, truth = a["tick"], a["wall"], a["truth"]
    rows = panel()["decision"]
    for k, (sid, end, week) in enumerate(rows):
        sh = corpus.shard(sid)
        assert sh.flags[end, 0] == 1 and sh.flags[end, 1]
        assert (sh.trade_day[end] + 3) // 7 == week
        assert (int(a["source"][k]), int(a["row"][k]), int(a["week"][k])) == (
            sid,
            end,
            week,
        )
        assert sh.segment[end - 64] == sh.segment[end]
        np.testing.assert_array_equal(sh.bars[0]["v"][end - 64 : end, :4], truth[k])
        assert sh.bars[0]["v"][end, 3] == a["anchor"][k]
        current = sh.time[end]
        clock = sh.time[end - 64 : end]
        np.testing.assert_array_equal(clock - current, wall[k])
        assert minute_queries(current, clock).shape == (64, 10)
    assert panel_fingerprint(a) == REF["panel_sha256"]
    link = np.diff(wall, axis=1) == 1
    eligible = link[:, :-1] & link[:, 1:]
    sign = np.sign(np.diff(truth[:, :, 3], axis=1))
    peak = (sign[:, :-1] > 0) & (sign[:, 1:] < 0)
    valley = (sign[:, :-1] < 0) & (sign[:, 1:] > 0)
    true_turns = eligible & (peak | valley)
    inside = np.arange(62) // 16 == (np.arange(62) + 2) // 16
    res = {}
    for s in ("42", "43"):
        price = a[f"P3-{s}-fixed"]
        official = score(price, truth, wall, a["anchor"], tick, a["week"], CFG)
        assert official == REF["scores"][s]
        d = np.diff(price[:, :, 3], axis=1)
        h = eligible & (
            (peak & (d[:, :-1] > 0) & (d[:, 1:] < 0))
            | (valley & (d[:, :-1] < 0) & (d[:, 1:] > 0))
        )
        four = (np.abs(price - truth) <= tick[:, None, None]).all(2)
        assert int(h[:, inside].sum()) == official["interior"]["hits"]
        assert int(four.sum()) == official["four_hits"]
        v = d / tick[:, None]
        logits = np.stack((-v, np.full_like(v, 0.5), v), -1)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        pk = p[:, :-1, 2] * p[:, 1:, 0]
        va = p[:, :-1, 0] * p[:, 1:, 2]
        prob = np.where(peak, pk, np.where(valley, va, 1 - pk - va))
        clipped = (prob < 1e-12) & eligible
        res[s] = dict(
            four_hits=int(four.sum()),
            interior_hits=int(h[:, inside].sum()),
            clipped=int(clipped.sum()),
            clipped_true=int((clipped & true_turns).sum()),
            clipped_interior=int(clipped[:, inside].sum()),
            interior_hits_with_four=int((h & inside & four[:, 1:-1]).sum()),
            interior_hits_with_a_leg_below_half_tick=int(
                (
                    h & inside & (np.minimum(np.abs(v[:, :-1]), np.abs(v[:, 1:])) < 0.5)
                ).sum()
            ),
        )
    omitted = np.isin(np.arange(1, 63), [31, 32, 47, 48])
    product_list = [r["product"] for r in snapshot()["files"]]
    breakdown = slices(
        {
            **{k: a[k] for k in ("source", "wall", "tick", "truth")},
            "price": a["P3-42-fixed"],
        },
        product_list,
    )
    assigned = sum(row["true_turns"] for row in breakdown["age"].values())
    assert assigned + int(true_turns[:, omitted].sum()) == int(true_turns.sum())
    return dict(
        age_assigned_true=assigned,
        windows=len(rows),
        bars=truth.shape[0] * truth.shape[1],
        linked_triples=int(eligible.sum()),
        true_turns=int(true_turns.sum()),
        interior=int(true_turns[:, inside].sum()),
        age_unassigned_true=int(true_turns[:, omitted].sum()),
        seeds=res,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--prices", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    args = p.parse_args()
    assert digest(args.prices) == REF["prices_sha256"]
    assert (
        digest(args.cache / "catalogue.json")
        == read_json(ROOT / "configs/fit_scales.json")["catalogue"]
    )
    corpus = Corpus(args.cache)
    with np.load(args.prices, allow_pickle=False) as arr:
        reference = reference_report(arr, corpus)
        reference["raw_month_files"] = raw_quotes(arr, args.raw)
    print(
        json.dumps(
            dict(
                release=digest(ROOT / "release.json"),
                panel=reference,
                synthetic=gradient_example(),
                qualified_draw_shares={
                    label: distribution(corpus, task)
                    for label, task in [
                        ("price_pool_before_view_filters", 0),
                        ("description16", 5),
                        ("description64", 6),
                        ("description256", 2),
                    ]
                },
                cuda_executed=False,
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
