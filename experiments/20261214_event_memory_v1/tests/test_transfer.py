import json
import os
import subprocess
import sys

import numpy as np
from src.common import ROOT
from src.diagnostics import paired_summary
from src.panel import labels
from src.transfer import compare, matching, order_accuracy


def test_event_needs_wick_and_three_later_closes_in_eight():
    p = np.zeros((5, 64, 4))
    p[:, 0, 1] = 1
    p[:, 63, 2] = -1
    p[:, 5:8, :] = 0.5
    p[1, 6, :] = 0
    p[2, 0, 3] = 0.5
    p[3, 0, 2] = -1
    p[4, 5:8, :] = 0
    p[4, 7:10, :] = 0.5
    np.testing.assert_array_equal(labels(np.exp(p))["acceptance"], [1, 0, -1, -1, 0])
    np.testing.assert_array_equal(
        labels(np.exp(-p[:, :, [0, 2, 1, 3]]))["acceptance"], [1, 0, -1, -1, 0]
    )


def test_rank_ties_and_class_balance():
    groups = [(0, np.arange(4), np.arange(4, 8))]
    a = np.zeros((8, 192))
    a[:, 0] = 1
    assert order_accuracy(groups, a, a, True)[0] == 0.5
    a[4:] *= -1
    assert order_accuracy(groups, a, a, True)[0] == 1.0
    y = np.arange(128) % 2
    d = compare(np.full(128, 0.6), np.full(128, 0.5), y, np.arange(128) // 4, True)
    assert d["lower95"] > 0.09 and d["support"]
    assert not compare(y, y, y, np.zeros(128))["support"]


def test_cross_product_and_earlier_only():
    a = dict(
        first=np.ones(24),
        net=np.zeros(24),
        activity=np.zeros(24),
        end=np.arange(24),
        product=np.arange(24),
        label=np.arange(24) % 2,
    )
    b = dict(first=[1], net=[0], activity=[0], start=[23], product=[0], label=[0])
    b = {k: np.array(v) for k, v in b.items()}
    _, u, v = matching(a, b)[0]
    assert len(u) == len(v) == 11 and 0 not in u and 23 not in v


def test_fresh_scorer_and_paired_guard(tmp_path):
    raw = tmp_path / "source"
    raw.mkdir()
    rng = np.random.default_rng(5)
    for i, n in enumerate((1200, 128)):
        ids = np.arange(n)
        a = ids % 2
        addr = np.column_stack([ids, ids * 0])
        bars = np.exp(rng.normal(size=(n, 64, 4)) * 0.01)
        bars[:, :, 1] = bars.max(2)
        bars[:, :, 2] = bars.min(2)
        np.save(
            raw / f"{['train', 'development'][i]}-ohlc.npy", np.tile(bars, (1, 8, 1))
        )
        labels = {
            f"{scale}_{k}": a
            for k in ["order", "duration", "recurrence"]
            for scale in (64, 512)
        }
        np.savez(
            raw / f"{['train', 'development'][i]}.npz",
            ohlc=bars,
            **labels,
            addr=addr,
            acceptance=a,
            repeat=a,
            touch=ids * 0,
            block=ids // 4,
            net=ids * 0,
            activity=ids * 0,
            first=ids * 0,
            product=ids * 0 + i,
            start=ids * 0 + i,
            end=ids * 0 + i,
        )
        z = np.zeros((n, 256), dtype=np.float16)
        z[:, 0] = a * 2 - 1
        np.savez(
            tmp_path / f"{['train', 'development'][i]}-vectors.npz",
            vector=z,
            whole=z,
            initial_64=np.ones_like(z),
            initial_512=np.ones_like(z),
            addr=addr,
            reversed_evidence=np.ones_like(z),
        )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [sys.executable, "-B", "-m", "src.transfer", str(tmp_path), str(raw)],
        cwd=ROOT,
        env=env,
        check=True,
    )
    report = json.loads((tmp_path / "transfer.json").read_text())
    assert report["scores"]["search"] == 1.0 and report["scores"]["probe_1024"] == 1.0
    assert report["comparisons"]["reversed_evidence"]["gain"] == 0.5
    with np.load(tmp_path / "answers.npz") as f:
        answers = dict(f)
    state = dict(
        price_mae_bp=2.0,
        upper_mae_bp=2.0,
        lower_mae_bp=2.0,
        peak_recall=0.9,
        valley_recall=0.9,
    )
    history = {
        "1": {
            "bands": {
                "65-256": dict(
                    status="scored",
                    turn_available=True,
                    metrics=state,
                    price=True,
                    turn=True,
                    wicks=True,
                )
            }
        }
    }

    def four(x):
        return {f"{a}-{s}": x for a in ["rank", "event"] for s in [42, 43]}

    panels = four(answers)

    def judge():
        return paired_summary(four(history), four(report), panels, four("same"))

    assert judge()["search_gain"] == "not_passed"
    for s in [42, 43]:
        panels[f"rank-{s}"] = dict(answers, search=np.full(n, 0.5))
    assert judge()["search_gain"] == "passed"
    assert judge()["process"]["primary_64"] == "not_passed"
    for seed in (42, 43):
        for question in ("order", "duration", "recurrence"):
            panels[f"rank-{seed}"]["64_" + question + "_prediction"] = np.full(n, 0.5)
    assert judge()["process"]["primary_64"] == "passed"
    assert judge()["process"]["by_question"]["512_order"]["better_than_rank"] is False
    import copy

    same_as_init = copy.deepcopy(report)
    for entry in same_as_init["process"].values():
        entry["checks"]["initial"].update(gain=0.0, lower_family=0.0)
    assert (
        paired_summary(four(history), four(same_as_init), panels, four("same"))[
            "process"
        ]["primary_64"]
        == "not_passed"
    )
    panels["event-43"] = dict(answers, repeat=1 - answers["repeat"])
    assert judge()["search_gain"] == "not_passed"
