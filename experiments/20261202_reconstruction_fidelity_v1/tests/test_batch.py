"""Independent oracles for the real source, model, objective and persistence paths."""

import copy
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.assets import load_checkpoint, save_checkpoint
from src.common import QUOTAS, digest
from src.dataset import Corpus, build, make_shard, verify_cache
from src.model import StateModel, calibrate, geometry
from src.objective import example_loss, field_coeff, optimizer, query_weights, update
from src.scales import fit
from src.views import U, blank_stats, sample, spans_for_mask


from synthetic_market import market, small

torch.set_num_threads(1)


def test_official_size_without_materializing_weights():
    with torch.device("meta"):
        model = StateModel("P3", blank_stats())
    assert [
        sum(p.numel() for p in m.parameters())
        for m in (model.encoder, model.history, model.describe)
    ] == [42610308, 2107911, 100754]


def test_score_and_value_sources():
    g = torch.tensor(
        [
            [
                [-2.0, -1.0, -2.0, -1.0, 1.0],
                [-1.0, 0.0, -1.0, 0.0, 1.0],
                [-5.0, 0.0, -5.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ]
    )
    phi, legal = geometry(g, torch.tensor([[1, 1, 1, 0, 1]], dtype=torch.bool))
    assert legal.sum(-1).tolist() == [[1, 3, 3, 0, 4]]
    torch.testing.assert_close(phi[0, 1, 2, 5], torch.tensor(0.2))
    assert phi[0, 2, 1, 6] == 1 and phi[0, 1, 2, 7] == 1
    model = small("P2", blank_stats())
    layer = model.encoder.layers[1]
    with torch.no_grad():
        for p in layer.parameters():
            p.zero_()
        layer.out.weight.copy_(torch.eye(168))
        layer.qkv.bias[2 * 168 :] = 2.0
    first = torch.zeros(1, 3, 5, 56)
    first[0, 0, :, 0] = torch.tensor([4.0, 8.0, 12.0, 900.0, 999.0])
    y, _ = layer(torch.zeros(1, 5, 168), phi, legal, first)
    torch.testing.assert_close(y[0, :, 0], torch.tensor([3.0, 5.0, 5.0, 0.0, 4.25]))
    assert torch.isfinite(y).all()


def test_mask_closure_and_future_invariance(corpus, tmp_path):
    t, raw = market()
    s1 = corpus.shard(0)
    stats = blank_stats()
    end = 290
    holes = np.array([230, 255])
    x = sample(s1, end, stats, holes)
    changed = raw.copy()
    for m in holes:
        changed[m : m + 8, :4] *= 1.07
        changed[m : m + 8, 4:] += 7
    changed[end + 1 :] *= 2
    make_shard(
        tmp_path / "s0000",
        {"id": 0, "product": "ag", "symbol": "SHFE.ag2312", "contract": "c"},
        t,
        changed,
        t,
        np.unique(t // 1440),
        np.ones_like(np.unique(t // 1440)),
    )
    from src.dataset import Shard

    y = sample(Shard(tmp_path / "s0000"), end, stats, holes)
    for key in (
        "x",
        "context",
        "geom",
        "period",
        "valid",
        "query",
        "facts",
        "block",
        "slot",
    ):
        np.testing.assert_array_equal(getattr(x, key), getattr(y, key))
    assert np.any(x.target[x.hidden, 0] != y.target[y.hidden, 0])
    assert x.hidden.sum() == 16
    with torch.no_grad():
        m = small("P3", stats)
        assert torch.equal(m.encode(x), m.encode(y))
    only_future = raw.copy()
    only_future[end + 1 :] *= 1.4
    make_shard(
        tmp_path / "s0001",
        {"id": 1, "product": "ag", "symbol": "SHFE.ag2312", "contract": "c"},
        t,
        only_future,
        t,
        np.unique(t // 1440),
        np.ones_like(np.unique(t // 1440)),
    )
    full = sample(corpus.shard(0), end, stats)
    replay = sample(Shard(tmp_path / "s0001"), end, stats)
    np.testing.assert_array_equal(full.x, replay.x)
    assert np.all(full.geom[:, 1] <= 0)


def test_missing_slot_and_partition_purge(tmp_path):
    from src.dataset import Shard

    t, raw = market()
    ix = np.arange(len(t)) != 282
    r = {"id": 0, "product": "ag", "symbol": "SHFE.ag2312", "contract": "c"}
    make_shard(
        tmp_path / "one",
        r,
        t[ix],
        raw[ix],
        t,
        np.unique(t // 1440),
        np.ones_like(np.unique(t // 1440)),
    )
    s = sample(Shard(tmp_path / "one"), 300, blank_stats())
    gap = (s.period == 0) & (s.age == 18)
    assert (
        gap.sum() == 1
        and not s.valid[gap][0]
        and not np.isfinite(s.target[gap, 0]).any()
    )
    assert not s.facts[s.block[gap][0], 4]
    assert not Shard(tmp_path / "one").flags[300, 3]
    extended = np.r_[t, t + 100 * 1440]
    make_shard(
        tmp_path / "two",
        r,
        extended,
        np.vstack((raw, raw)),
        extended,
        np.unique(extended // 1440),
        np.ones_like(np.unique(extended // 1440)),
    )
    other = Shard(tmp_path / "two")
    assert other.flags[len(t), 0] == 1 and not other.flags[len(t), 1:].any()


def test_blocks_prices_and_restore_order(corpus):
    stats = blank_stats()
    s = sample(corpus.shard(0), 300, stats)
    old = s.period == 0
    idx = np.flatnonzero((s.block == 0) & old)
    assert s.facts[0, 4] == 1 and np.array_equal(s.slot[idx], np.arange(16))
    np.testing.assert_allclose(
        s.facts[0, :2], np.log(s.physical[idx, 3]) @ U, atol=5e-8
    )
    np.testing.assert_allclose(
        np.expm1(s.facts[0, 2]), s.physical[idx, 4].sum(), rtol=2e-6
    )
    m = small("P3", stats)
    z = m.encode(s)
    order = idx[[13, 2, 13]]

    def read(indices):
        return m.read(z, s.query, s.period, s.current, s.block, s.slot, indices)[0]

    answer = read(order)
    torch.testing.assert_close(
        answer, torch.cat([read([i]) for i in order]), atol=2e-6, rtol=2e-5
    )
    fixed = read(idx).detach().numpy()
    np.testing.assert_allclose(fixed[:, 0] @ U, s.facts[0, :2], atol=1e-9)
    np.testing.assert_allclose(
        np.expm1(fixed[:, 4]).sum(), np.expm1(float(s.facts[0, 2])), atol=1e-7
    )
    np.testing.assert_allclose(
        np.expm1(fixed[-1, 6]) - np.expm1(fixed[0, 5]),
        np.sinh(float(s.facts[0, 3])),
        atol=1e-7,
    )


def test_projection_jacobian_and_state_gradient():
    y = torch.randn(1, 16, 7, dtype=torch.float64, requires_grad=True)
    facts = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    basis = torch.tensor(U)
    fixed = calibrate(y, facts, torch.ones(1), basis)
    g = torch.arange(16, dtype=torch.float64)
    grad = torch.autograd.grad((fixed[0, :, 0] * g).sum(), y)[0][0, :, 0]
    torch.testing.assert_close(grad, g - basis @ (basis.T @ g))
    model = small("P3", blank_stats())
    h = torch.randn(2, 168, requires_grad=True)
    after = model.encoder.norm(h)
    after.retain_grad()
    z = model.pack(after, torch.zeros(2, 32, 5, requires_grad=True))
    z[:, 160:].square().sum().backward()
    assert after.grad[:, 8:].abs().sum() == 0 and h.grad[:, 8:].abs().sum() > 0


def test_joint_update_and_exact_resume(corpus, tmp_path):
    stats = blank_stats()
    for arm in ("P2", "P3"):
        m = small(arm, stats)
        opt = optimizer(m)
        tr = update(m, opt, corpus, stats, 42, 1, 3, quotas=(2, 1, 1))
        assert [x[0] for x in tr["exposure"]] == [0, 1, 2, 0]
        assert min(tr["grad_norms_E_D_A"]) > 0
        assert {int(v["step"]) for v in opt.state.values()} == {1}
        save_checkpoint(tmp_path / arm, m, opt, 1, [tr], "run", True)
        next1 = update(m, opt, corpus, stats, 42, 2, 3, quotas=(2, 1, 1))
        recovered = small(arm, stats, 99)
        opt2 = optimizer(recovered)
        assert load_checkpoint(tmp_path / arm, "last", recovered, opt2, "run")[0] == 1
        next2 = update(recovered, opt2, corpus, stats, 42, 2, 3, quotas=(2, 1, 1))
        assert next1 == next2
        for a, b in zip(m.parameters(), recovered.parameters()):
            assert torch.equal(a, b)
    assert QUOTAS == (32, 16, 16)


def test_field_law_and_separate_training_routes(corpus):
    s = sample(corpus.shard(0), 290, blank_stats())
    w = query_weights(s)
    assert np.isclose(w.sum(), 1) and w[s.current].sum() == 0
    np.testing.assert_allclose(
        field_coeff(np.r_[1, 0, 0, 0, 0, 1, 0, 0, 0]), [0.75, 0, 0, 0, 0, 0.25, 0, 0, 0]
    )
    m = small("P3", blank_stats())
    for task in range(3):
        rr = np.random.default_rng(715)
        hidden = spans_for_mask(corpus.shard(0), 290, rr) if task == 1 else ()
        s = sample(corpus.shard(0), 290, blank_stats(), hidden)
        m.zero_grad(set_to_none=True)
        val, _ = example_loss(m, s, task, rr)
        val.backward()
        for module, want in (
            (m.encoder, True),
            (m.history, task < 2),
            (m.describe, task == 2),
        ):
            present = any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in module.parameters()
            )
            assert present == want


def test_raw_parquet_to_dataset_source_checks_and_train_only_fits(tmp_path):
    t, raw = market()
    root = tmp_path / "raw"
    for d in ("month_contracts/bars/ag", "main", "mapping"):
        (root / d).mkdir(parents=True)
    p = root / "month_contracts/bars/ag/c.parquet"
    from src.dataset import FIELDS

    table = pa.table(
        {
            "datetime_nano": (t - 480) * 60_000_000_000,
            "datetime": (t * 60).astype("datetime64[s]"),
            **dict(zip(FIELDS, raw.T)),
        }
    )
    pq.write_table(table, p)
    main = root / "main/ag.parquet"
    pq.write_table(table.select(["datetime", "datetime_nano"]), main)
    mapping = root / "mapping/ag.csv"
    mapping.write_text(
        "date,underlying\n2022-07-04,SHFE.ag2312\n2022-07-05,SHFE.ag2312\n"
    )
    rec = {
        "id": 0,
        "product": "ag",
        "symbol": "SHFE.ag2312",
        "contract": "SHFE.ag202312",
        "rows": len(t),
        "first": str(np.datetime64(int(t[0]), "m")),
        "last": str(np.datetime64(int(t[-1]), "m")),
        "path": p.relative_to(root).as_posix(),
        "bytes": p.stat().st_size,
        "sha256": digest(p),
    }
    man = {
        "files": [rec],
        "clocks": {"ag": {"main": digest(main), "mapping": digest(mapping)}},
    }
    cache = tmp_path / "work"
    build(root, cache, man)
    verify_cache(cache)
    scales = fit(Corpus(cache), 8)
    assert all(np.isfinite(value).all() for value in scales.values())
    assert scales["f_on"][0] == 1 and np.all(scales["f_sd"] >= 1e-6)
    with pytest.raises(ValueError, match="SHA256"):
        rec["sha256"] = "0" * 64
        build(root, tmp_path / "bad", man)
    with pytest.raises(ValueError, match="Prepared file changed"):
        (cache / "s0000/time.npy").write_bytes(b"corrupt")
        verify_cache(cache)


def test_batch_axis_permutation_and_two_gradients(corpus):
    from src.model import Encoder

    torch.manual_seed(7)
    net = Encoder(width=168, heads=3, ffn=48, layers=2)
    x, ctx = torch.rand(2, 5, 28), torch.rand(2, 5, 8)
    p = torch.tensor([[0, 1, 0, 2, 3]] * 2)
    g = torch.tensor(
        [
            [
                [-5.0, -4.0, -5.0, -4.0, 1.0],
                [-5.0, -1.0, -5.0, -1.0, 1.0],
                [-2.0, -1.0, -2.0, -1.0, 1.0],
                [-1.0, 0.0, -1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ]
        * 2
    )
    good = torch.tensor([[1, 1, 1, 1, 0]] * 2, dtype=torch.bool)
    h = net(x, ctx, p, g, good)
    perm = torch.tensor([2, 0, 4, 1, 3])
    torch.testing.assert_close(
        net(x[:, perm], ctx[:, perm], p[:, perm], g[:, perm], good[:, perm]), h
    )
    changed = x.clone()
    changed[1] *= 3
    torch.testing.assert_close(net(changed, ctx, p, g, good)[0], h[0])
    h[:, 0].sum().backward()
    assert (net.layers[0].relation[0].weight.grad == 0).all()
    assert net.layers[0].relation[-1].weight.grad.abs().sum() > 0


def test_full_mixed_quota_and_independent_gradient_oracle(corpus):
    stats = blank_stats()
    m = small("P3", stats)
    reference = copy.deepcopy(m)
    o1, o2 = optimizer(m), optimizer(reference)
    expected = []
    gradients = []
    for task, count in enumerate((2, 1, 1)):
        rr = np.random.default_rng(np.random.SeedSequence([42, 1, task, 0]))
        sid, row = corpus.draw(0, 5 if task == 2 else task, rr)
        shard = corpus.shard(sid)
        hidden = spans_for_mask(shard, row, rr) if task == 1 else ()
        loss, _ = example_loss(
            reference, sample(shard, row, stats, hidden), task, rr, 0
        )
        if task == 0:
            rr = np.random.default_rng(np.random.SeedSequence([42, 1, 0, 1]))
            sid, row = corpus.draw(0, 0, rr)
            other, _ = example_loss(
                reference, sample(corpus.shard(sid), row, stats), task, rr
            )
            loss = (loss + other) / 2
        weighted = loss * (1.0, 0.25, 0.1)[task]
        grad = torch.autograd.grad(
            weighted, list(reference.parameters()), retain_graph=True, allow_unused=True
        )
        gradients.append(
            torch.cat(
                [
                    (g if g is not None else torch.zeros_like(p)).flatten()
                    for g, p in zip(grad, reference.parameters())
                ]
            ).double()
        )
        expected.append(weighted)
    sum(expected).backward()
    for mod in (reference.encoder, reference.history, reference.describe):
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
    for g in o2.param_groups:
        from src.objective import rate

        g["lr"] = rate(1, 3)
    o2.step()
    actual = update(m, o1, corpus, stats, 42, 1, 3, (2, 1, 1), measure_gradients=True)
    gram = torch.stack(gradients) @ torch.stack(gradients).T
    np.testing.assert_allclose(
        actual["weighted_gradient_gram"], gram.numpy(), atol=2e-6, rtol=2e-5
    )
    for a, b in zip(m.parameters(), reference.parameters()):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=2e-4)
    m2 = small("P2", stats)
    info = update(m2, optimizer(m2), corpus, stats, 43, 1, 3)
    assert np.bincount(np.array(info["exposure"])[:, 0]).tolist() == [32, 16, 16]
    assert np.isfinite(info["loss"]).all()




def test_package_and_independent_restore(tmp_path, monkeypatch):
    import src.assets as assets

    exp = tmp_path / "exp"
    exp.mkdir()
    (exp / "launch.py").write_text("print(1)")
    (exp / "release.json").write_text(
        json.dumps({"files": {"launch.py": digest(exp / "launch.py")}})
    )
    monkeypatch.setattr(assets, "ROOT", exp)
    folder = tmp_path / "preflight"
    for arm in ("P2", "P3"):
        leaf = folder / arm
        (leaf / "weights").mkdir(parents=True)
        (leaf / "weights/last.pt").write_bytes(arm.encode())
        (leaf / "checkpoints.json").write_text(
            json.dumps(
                {
                    "last": {
                        "path": "weights/last.pt",
                        "sha256": digest(leaf / "weights/last.pt"),
                    }
                }
            )
        )
    pkg = assets.export_run(folder, tmp_path / "download")
    assert assets.verify_package(pkg)["files"] == 6
    restored = assets.restore_package(pkg, tmp_path / "restore")
    assert (restored / "run/P3/weights/last.pt").read_bytes() == b"P3"
    with pytest.raises(FileExistsError):
        assets.restore_package(pkg, restored)
    pkg.write_bytes(pkg.read_bytes()[:-4])
    with pytest.raises(ValueError, match="Outer"):
        assets.verify_package(pkg)






def test_end_to_end_batched_states_and_distinct_addresses(corpus):
    stats = blank_stats()
    samples = [sample(corpus.shard(0), e, stats) for e in (280, 200)]
    requests = [[12, 2, 12], [1, 9, 5]]
    for arm in ("P2", "P3"):
        m = small(arm, stats)
        z = m.encode(samples)
        fields = [
            [getattr(s, k) for s in samples]
            for k in ("query", "period", "current", "block", "slot")
        ]
        result, _, _ = m.read(z, *fields, requests)
        assert result.shape == (2, 3, 7)
        for i, s in enumerate(samples):
            zs = m.encode(s)
            torch.testing.assert_close(z[i], zs[0], atol=2e-6, rtol=2e-5)
            single = m.read(
                zs, s.query, s.period, s.current, s.block, s.slot, requests[i]
            )[0]
            torch.testing.assert_close(result[i], single, atol=2e-6, rtol=2e-5)


def test_padding_severs_labels_but_preserves_slots_and_local_truth(tmp_path):
    from src.dataset import Shard
    from src.metrics import history_evidence

    t, raw = market()
    # Each near miss is a legitimate source observation under the handoff predicate.
    raw[140] = [100, 100, 100, 100, 0, 30, 30]
    raw[141] = [100, 100, 100, 100, 1, 30, 30]
    raw[142] = [100, 101, 100, 100, 0, 30, 30]
    raw[143] = [100, 100, 100, 100, 0, 30, 31]
    rec = {"id": 0, "product": "ag", "symbol": "SHFE.ag2312", "contract": "c"}
    days = np.unique(t // 1440)
    _, quality = make_shard(tmp_path / "pad", rec, t, raw, t, days, np.ones(len(days)))
    shard = Shard(tmp_path / "pad")
    assert quality["source_padded"] == 1
    np.testing.assert_array_equal(shard.time, t)
    assert np.isnan(shard.bars[0]["v"][140]).all()
    assert np.isfinite(shard.bars[0]["v"][141:144]).all()
    assert not shard.flags[140, 1:].any()
    assert not shard.flags[176, 4] and shard.flags[177, 4]
    assert not shard.flags[204, 5] and shard.flags[205, 5]
    assert not shard.flags[-1, 3]
    for bar in shard.bars[1:]:
        spans_pad = (bar["a"] <= 140) & (bar["b"] >= 140)
        assert np.isnan(bar["v"][spans_pad]).all()
    for rng in range(12):
        starts = spans_for_mask(shard, 220, np.random.default_rng(rng))
        assert all(140 not in range(s, s + 8) for s in starts)
    s = sample(shard, 220, blank_stats())
    before = (s.period == 0) & (s.age == 81)
    assert (
        np.isnan(s.target[before, 0]).all() and np.isfinite(s.target[before, 2:]).all()
    )
    assert not s.reachable[before].any()
    evidence = history_evidence(
        s, np.nan_to_num(s.target), np.nan_to_num(s.target), blank_stats()
    )
    assert (
        evidence["failed_blocks"] == 0 and evidence["blocks_outside_price_support"] > 0
    )


def test_official_friday_night_roll_breaks_labels_and_moves_month_and_week(tmp_path):
    from src.calendar_rules import trading_calendar
    from src.dataset import Shard

    def minutes(x):
        return np.datetime64(x, "m").astype(int)

    days = np.array(["2023-06-30", "2023-07-03"], dtype="datetime64[D]").astype(int)
    fri = minutes("2023-06-30T14:59")
    night = minutes("2023-06-30T21:00") + np.arange(330)
    t = np.r_[fri, night, minutes("2023-07-03T09:00")]
    day, reg = trading_calendar(t, days, np.array([1, 2]))
    assert day[0] == days[0] and (day[1:] == days[1]).all()
    assert reg[0] == 1 and (reg[1:] == 2).all()
    assert (day[1] + 3) // 7 == (days[0] + 3) // 7 + 1
    late = minutes("2023-07-03T21:00")
    assert trading_calendar(np.array([late]), days, np.array([1, 2]))[0][0] == -1
    _, bars = market()
    raw = np.vstack([bars[0], bars, bars[-1]])
    rec = {"id": 0, "product": "ag", "symbol": "SHFE.ag2312", "contract": "c"}
    for key, regimes in (("roll", [1, 2]), ("same", [1, 1])):
        groups, _ = make_shard(tmp_path / key, rec, t, raw, t, days, np.array(regimes))
        shard = Shard(tmp_path / key)
        end = np.searchsorted(shard.time, night[5])
        s = sample(shard, end, blank_stats())
        prior = (s.period == 0) & (s.age == end)
        assert np.isfinite(s.target[prior, 0]).all() == (key == "same")
        assert groups[0][3] + 1 == groups[1][3]


def test_short_horizon_labels_and_balanced_update(corpus):
    from src.common import DESCRIPTION_POOLS, HORIZONS

    stats = blank_stats()
    model = small("P2", stats)
    for end, eligible in [(18, 1), (66, 2), (280, 3)]:
        s = sample(corpus.shard(0), end, stats)
        assert np.isfinite(s.desc.reshape(3, 6)).all(1).tolist() == [
            k < eligible for k in range(3)
        ]
        for h in range(eligible):
            model.zero_grad()
            loss, _ = example_loss(model, s, 2, np.random.default_rng(1), h)
            loss.backward()
            active = (
                list(model.describe.parameters())[-1].grad.reshape(3, 6).abs().sum(1)
                > 0
            )
            assert active.tolist() == [k == h for k in range(3)]
    opt = optimizer(model)
    for step in (1, 2, 3):
        result = update(model, opt, corpus, stats, 11, step, 3, (1, 1, 16))
        expected = [5, 5, 5]
        expected[step - 1] += 1
        assert result["description_counts"] == expected
        assert result["loss"][2] == pytest.approx(
            np.mean(result["description_loss_by_horizon"])
        )
        endpoints = [(sid, r) for task, sid, r in result["exposure"] if task == 2]
        for horizon, (sid, r) in zip(result["description_horizon_minutes"], endpoints):
            assert corpus.shard(sid).flags[
                r, 1 + DESCRIPTION_POOLS[HORIZONS.index(horizon)]
            ]


def test_hour_readback_masks_and_single_address(corpus):
    from src.model import apply_hour_fact

    stats = blank_stats()
    shard = corpus.shard(0)
    end = 300
    s = sample(shard, end, stats)
    m = small("P3", stats)
    valid = np.flatnonzero(s.facts[28:, 4]) + 28
    assert set(valid) == {28, 29}
    for g in valid:
        (i,) = np.flatnonzero(s.block == g)
        o, h, low, c, v = s.physical[i, :5]
        oracle = [
            np.log(c / o),
            np.log(h / max(c, o)),
            np.log(min(c, o) / low),
            np.log1p(v),
        ]
        np.testing.assert_allclose(s.facts[g, :4], oracle, atol=1e-6)
        post, prior, count = m.read(
            m.encode(s), s.query, s.period, s.current, s.block, s.slot, [i]
        )
        assert count == 1
        np.testing.assert_allclose(post.detach().numpy()[0, 1:5], oracle, atol=1e-6)
        torch.testing.assert_close(post[:, [0, 5, 6]], prior[:, [0, 5, 6]])
        torch.testing.assert_close(
            post, apply_hour_fact(prior, torch.tensor(s.facts[g : g + 1]))
        )
    last = shard.bars[3][shard.bars[3]["b"] < end][-1]
    masked = sample(shard, end, stats, (int(last["a"]),))
    assert not masked.facts[28].any()
    assert not s.facts[30:].any()
