"""Calibration and selection never use a development metric or a live model."""

import copy
import json
import numpy as np
import pytest
import torch
from src.identity import CFG
from src.calibration import addresses, calibrate, validate, propose, decide, report
from src.data import plan
from src.matrix import Matrix
from src.cli import write_plan, verify
from src.delivery import checkpoint, restore
from test_trial import panel


def test_reference_and_bounds():
    w = np.array(CFG["weights"])
    assert np.allclose(propose([w, w]), w)
    q = [0.259, 0.03, 0.33, 0.37, 0.011]
    for x in (q, [1e-8, 0.10, 0.30, 0.35, 0.24999999], [0.20, 0.3, 0.04, 0.36, 0.10]):
        a = np.array(propose([x, q]))
        assert a.sum() == pytest.approx(1)
        assert np.all((a >= 0.5 * w) & (a <= 2 * w))
        assert list(a) == propose([q, x])
    t = propose([q, q])
    assert t[1] > w[1] and t[2] < w[2]
    for bad in [np.zeros(5), np.ones(5), np.full(5, np.nan)]:
        with pytest.raises(ValueError):
            propose([bad, w])


def test_real_schedule_ids_only():
    ids = addresses({s: plan(s, 5726) for s in CFG["seeds"]})
    a, b = [
        set(np.concatenate([r[i][:, :, 0].ravel() for r in ids.values()]))
        for i in (0, 1)
    ]
    assert len(a) == 1188 and len(b) == 973 and a.isdisjoint(b)
    for fit, check in ids.values():
        assert fit.shape == (40, 16, 5) and check.shape == (32, 16, 5)
        for v in fit, check:
            assert (
                np.unique(v[:, :, 3], return_counts=True)[1].tolist()
                == [len(v) * 4] * 4
            )


def test_reject_one_bad_seed_and_ties():
    def rec(shares, weights, n):
        x = np.zeros((n, 61))
        x[:, 11:16] = shares
        x[:, 16:21] = shares
        return dict(weights=weights, trace=x.tolist(), initial="a", addresses="b")

    w = CFG["weights"]
    q = [0.25, 0.03, 0.33, 0.37, 0.02]
    # Use exactly the same means as the proposal, including double-precision summation.
    can = propose([np.tile(q, (32, 1)).mean(0)] * 2)
    rows = dict(fit={}, original={}, candidate={})
    for seed in ("103", "104"):
        rows["fit"][seed] = rec(q, w, 40)
        rows["original"][seed] = rec(q, w, 32)
        rows["candidate"][seed] = rec(w, can, 32)
    assert decide(rows)["selected"] == "candidate"
    rows["candidate"]["104"] = rec(q, can, 32)
    assert decide(rows)["weights"] == w
    rows["candidate"]["104"] = rec([0.96, 0.01, 0.01, 0.01, 0.01], can, 32)
    assert decide(rows)["selected"] == "original"
    rows["candidate"]["104"]["initial"] = "other"
    with pytest.raises(ValueError, match="initialization"):
        decide(rows)


def test_fresh_pair_check_plan_and_checkpoint(tmp_path, monkeypatch):
    for k, v in dict(steps=64, pilot=4, pairs=2).items():
        monkeypatch.setitem(CFG, k, v)
    monkeypatch.setitem(
        CFG, "calibration", dict(CFG["calibration"], warmup=0, measure_steps=4)
    )
    cpu = torch.device("cpu")
    torch.set_num_threads(1)
    tr = panel(128)
    streams = {k: plan(k, len(tr)) for k in CFG["seeds"]}
    base = list(CFG["weights"])
    obj = json.loads(json.dumps(calibrate(tr, streams, cpu)))
    w = validate(obj, streams)
    assert CFG["weights"] == base
    report(obj["decision"])
    for seed in CFG["seeds"]:
        trial = Matrix(seed, cpu, w)
        assert trial.step == 0 and not trial.opts["D"].state
        for i in range(CFG["pilot"]):
            trial.advance(torch.tensor(tr.q), torch.tensor(streams[seed]), i == 0)
        ref = obj["runs"][obj["decision"]["selected"]][str(seed)]
        assert ref["final"] == trial.hashes()["D"]
        assert [r["D"] for r in trial.log] == ref["trace"]
    addr = {f"plan-{s}": v for s, v in streams.items()}
    stats = dict(estimated_seconds=1, pilots=[dict(loss_weights=w)] * 2)
    # Only a throwaway test fixture. No real identity, no CUDA entrypoint.
    token = write_plan(tmp_path, {}, {}, addr, stats, calibration=obj)
    assert verify(tmp_path, {}, {}, addr) == token
    checkpoint(tmp_path, trial, token, {})
    assert restore(tmp_path, seed, cpu, token, w)[0].hashes() == trial.hashes()
    with pytest.raises(ValueError, match="weights"):
        restore(tmp_path, seed, cpu, token, [0.1, 0.1, 0.1, 0.1, 0.6])
    for path in ("decision", "addresses", "share"):
        bad = copy.deepcopy(obj)
        if path == "decision":
            bad["decision"]["weights"][0] += 0.02
        if path == "addresses":
            bad["runs"]["fit"]["103"]["addresses"] = "wrong"
        if path == "share":
            bad["runs"]["original"]["104"]["trace"][1][16] += 0.1
        with pytest.raises(ValueError):
            validate(bad, streams)
