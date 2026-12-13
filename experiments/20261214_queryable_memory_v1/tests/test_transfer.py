import json
import subprocess
import sys

import numpy as np
import pytest
from src.common import ROOT
from src.diagnostics import paired_summary
from src.transfer import compare, nearest, nested


def panel(start, n):
    rng = np.random.default_rng(start)
    times = np.arange(n) * 1024 + start
    idx = np.arange(n)
    c = 1000 + np.cumsum(rng.normal(size=(n, 256)), axis=1)
    return dict(
        label=idx % 2,
        product=(idx % 7).astype(str),
        addr=np.stack([idx, idx], 1),
        start=times,
        end=times + 511,
        direction=np.sign(c[:, -1] - c[:, 0]),
        block=idx // 10,
        ohlc=np.repeat(c[:, :, None], 4, axis=2),
    )


def test_independent_transfer_process(tmp_path):
    rng = np.random.default_rng(8)
    for name, n, start in [("train", 1600, 0), ("development", 128, 3000000)]:
        p = panel(start, n)
        np.savez(tmp_path / (name + ".npz"), **p)
        v = rng.normal(size=(n, 256)).astype("f2")
        np.savez(tmp_path / (name + "-vectors.npz"), vector=v, addr=p["addr"])
    subprocess.run(
        [sys.executable, "-B", "-m", "src.transfer", str(tmp_path), str(tmp_path)],
        check=True,
        cwd=ROOT,
    )
    summary = json.loads((tmp_path / "transfer.json").read_text())
    assert summary["bank"] == 1600 and summary["n"] == 128
    assert all(x["support"] for x in summary["comparisons"].values())
    with np.load(tmp_path / "answers.npz") as a:
        assert a["indices"].shape == (128, 10)
        assert np.all(a["indices"] % 7 != np.arange(128)[:, None] % 7)
        for n in (64, 256, 1024):
            assert a["baseline_labels"][a["training_indices"][:n]].sum() == n // 2


def test_unseen_and_short_support():
    a = panel(0, 100)
    b = panel(31000, 4)
    _, ids = nearest(a, b, np.arange(100)[:, None], np.full((4, 1), 100))
    assert np.all(a["end"][ids] < b["start"][:, None])
    assert not compare(a["label"], a["label"], a["label"], np.arange(100) % 7)[
        "support"
    ]
    with pytest.raises(ValueError):
        nested(a["label"])


def test_paired_decision_is_conjunctive():
    cases = ["dense-42", "moe-42", "dense-43", "moe-43"]
    cell = dict(
        status="scored",
        turn_available=True,
        turn=True,
        price=True,
        wicks=False,
        metrics=dict(price_mae_bp=10, peak_recall=0.6, valley_recall=0.6),
    )
    score = {k: {"1": {"bands": {"65-256": cell}}} for k in cases}
    cmp = dict(gain=0.1, lower95=0.05, lower975=0.01, support=True)
    val = {k: {"comparisons": {"probe": cmp, "search": cmp}} for k in cases}
    a = panel(0, 100)
    y = a["label"]
    answers = {
        k: dict(
            query=a["addr"],
            bank=a["addr"],
            label=y,
            block=a["block"],
            training_indices=np.arange(20),
            search_ref=y,
            probe_ref=y,
            search=y if k.startswith("moe") else 1 - y,
            probe=y,
        )
        for k in cases
    }
    h = dict.fromkeys(cases, "a")
    assert paired_summary(score, val, answers, h)["moe_gain"] == "passed"
    answers["moe-43"]["search"] = 1 - y
    assert paired_summary(score, val, answers, h)["moe_gain"] == "not_passed"
    h["moe-43"] = "b"
    with pytest.raises(ValueError):
        paired_summary(score, val, answers, h)
