"""Verify frozen sample pools and baseline reports with data arithmetic only."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import pyarrow.parquet as pq

from src.common import ROOT, digest, read_json
from src.dataset import snapshot
from src.data import open_data, mask_pair, minute_rows, second_view
from src.evaluation import score, slices
from src.sampling import TrainingCorpus, eligibility
from src.train import CFG, REF, TARGETS, panel_fingerprint
from src.training import draw_step, price_loss
from src.views import sample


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
        implemented_loss=actual.item(),
        implemented_gradient=gradient[0, :3].tolist(),
        analytical_log_loss=stable.item(),
        log_gradient=alternative[0, :3].tolist(),
    )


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


def main():
    cli = argparse.ArgumentParser()
    for k in ("cache", "prices", "raw"):
        cli.add_argument("--" + k, required=True, type=Path)
    args = cli.parse_args()
    corpus, stats = open_data(args.cache, args.raw)
    training = TrainingCorpus(corpus, TARGETS["ticks"])
    assert training.summary() == read_json(ROOT / "configs/training_pools.json")
    products = [r["product"] for r in snapshot()["files"]]
    max_error = {}
    for kind, pool in training.pools.items():
        mass = np.diff(np.r_[0.0, pool.cdf])
        by_product = np.asarray(products)[pool.ranges[:, 0]]
        prob = [mass[by_product == p].sum() for p in sorted(set(by_product))]
        max_error[kind] = float(np.abs(np.array(prob) - 1 / len(prob)).max())
        assert max_error[kind] < 1e-10
    # Across all price-qualified files, compare the vector index against actual
    # constructed inputs on clean, early, positive and negative addresses.
    rng = np.random.default_rng(841)
    checked = Counter()
    for sid in sorted(map(int, TARGETS["ticks"])):
        sh = corpus.shard(sid)
        fit = np.flatnonzero(
            (sh.flags[:, 0] == 0)
            & (sh.flags[:, 1] > 0)
            & (np.arange(len(sh.time)) >= 65)
        )
        if not len(fit):
            continue
        masks = eligibility(sh, int(fit[-1] + 1), True)
        chosen = {int(fit[0]), int(fit[-1])}
        for key in ("delta", "similar", "mask"):
            for support in (masks[key][fit], ~masks[key][fit]):
                pool = fit[support]
                if len(pool):
                    chosen.add(int(rng.choice(pool)))
        for end in sorted(chosen):
            s = sample(sh, end, stats)
            has_price = np.isfinite(s.target[minute_rows(s), 0]).any()
            actual = dict(
                mask=has_price and mask_pair(sh, end, rng) is not None,
                similar=has_price and second_view(s, stats, rng) is not None,
                delta=has_price
                and sh.flags[end - 1, 0] == 0
                and sh.flags[end - 1, 1]
                and sh.time[end] - sh.time[end - 1] == 1
                and sh.segment[end - 1] == sh.segment[end],
            )
            for key, flag in actual.items():
                assert bool(flag) == masks[key][end], (sid, end, key)
                checked[key + ("_eligible" if flag else "_ineligible")] += 1
    step_signatures = {}
    for seed in CFG["seeds"]:
        step_signatures[seed] = []
        for step in (1, 2):
            items, signature = draw_step(training, stats, seed, step)
            assert all(len(block) == 16 for block in items.values())
            assert all(s.hidden.sum() == 16 for s in items["mask"])
            counts = np.bincount(
                [s.horizon for s in items["desc"]], minlength=3
            ).tolist()
            assert counts == ([6, 5, 5] if step == 1 else [5, 6, 5])
            step_signatures[seed].append(dict(step=step, sha256=signature, desc=counts))
    assert digest(args.prices) == REF["prices_sha256"]
    summary = {}
    with np.load(args.prices, allow_pickle=False) as a:
        assert panel_fingerprint(a) == REF["panel_sha256"]
        files = raw_quotes(a, args.raw)
        for seed in ("42", "43"):
            price = a[f"P3-{seed}-fixed"]
            observed = score(
                price, a["truth"], a["wall"], a["anchor"], a["tick"], a["week"], CFG
            )
            assert observed == REF["scores"][seed]
            groups = slices(
                dict(
                    price=price,
                    **{k: a[k] for k in ("truth", "wall", "tick", "source")},
                ),
                products,
            )["age"]
            assert (
                sum(x["true_turns"] for x in groups.values())
                == observed["turns"]
                == 11904
            )
            assert sum(x["hits"] for x in groups.values()) == observed["hits"]
            assert sum(x["center_four_and_turn_hits"] for x in groups.values()) == sum(
                observed[k]["price_at_turn"]["center_four_hits"]
                for k in ("interior", "seam")
            )
            center = observed["interior"]["price_at_turn"]["center_four_hits"]
            assert center == {"42": 52, "43": 57}[seed]
            summary[seed] = dict(
                four_hits=observed["four_hits"],
                interior_hits=observed["interior"]["hits"],
                joint_interior=center,
                age_group_true_turns={k: v["true_turns"] for k, v in groups.items()},
            )
    gradient = gradient_example()
    assert np.allclose(gradient["implemented_gradient"], gradient["log_gradient"])
    print(
        json.dumps(
            dict(
                formal_cuda_runs=0,
                raw_files=files,
                baseline=summary,
                pool_sha256=digest(ROOT / "configs/training_pools.json"),
                max_product_mass_error=max_error,
                actual_view_checks=checked,
                fit_steps=step_signatures,
                gradient=gradient,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
