"""All prices and weights below are synthetic."""

import numpy as np
import pytest
import torch
from src.attention import Memory
from src.cli import save_plan, verify_plan
from src.data import Panel, batch, gather, plan, prices
from src.delivery import arrays, bundle, checkpoint, export, restore, stamp, tensor_file
from src.evaluate import cells, decide, draws, evaluate
from src.guards import graph, hidden_test, witness
from src.history import local, random_pool, scene, take, targets
from src.identity import CFG, ROOT, save, sha
from src.learner import Study, routes
from src.panel import masking, natural
from src.parents import archive, fingerprint, frozen
from src.probes import extract, measure_mask
from src.transport import encode
from src.wicks import WICK_GROUPS, find_wicks


def fake(n=36, seed=12):
    rng = np.random.default_rng(seed)
    c = rng.integers(-70, 71, (n, 2, 735)).cumsum(2) + 8000000
    o = c + rng.integers(-60, 61, c.shape)
    h = np.maximum(c, o) + rng.integers(0, 65, c.shape)
    lo = np.minimum(c, o) - rng.integers(0, 65, c.shape)
    return Panel(
        [("p", "f", i % 3, i, i, 1) for i in range(n)],
        np.stack([o, h, lo, c], -1) / 100,
    )


def inputs(p, seed=103):
    torch.manual_seed(seed)
    orig = Memory()
    torch.manual_seed(seed + 10)
    net = Memory().requires_grad_(False).eval()
    q = torch.tensor(p.q[:16])
    ids = torch.arange(2)
    x = gather(q[:2], ids, torch.ones_like(ids))
    z = net(x, True)
    anchor = torch.tensor(p.grid[:16, :, 0, 0])
    a = torch.tensor(p.grid[:2, :, 1, 0].reshape(-1))
    v = {
        "A": z.long(),
        "A_read": net.read(z),
        "A_example": torch.tensor(list(encode(z[0].numpy())), dtype=torch.uint8),
        "anchor": a,
        "ohlc": torch.tensor(prices(x.numpy(), a.numpy())),
    }
    par = dict(
        seed=seed,
        initial=fingerprint(orig),
        digest=fingerprint(net),
        sample=dict(q=q, anchor=anchor),
        model=net.state_dict(),
        witness=v,
    )
    return par


def study(p):
    a = inputs(p)
    return Study(103, frozen(a, torch.device("cpu")), torch.device("cpu"))


def sample(p):
    q = torch.tensor(p.q)
    x, _, _, vis = batch(q, torch.tensor(masking(p, 405)[::8][:16]))
    return x, vis


def test_mask_and_gradients():
    p = fake()
    s = study(p)
    x, v = sample(p)
    graph(s)
    assert hidden_test(s, x[:5]) == 24
    old = s.hashes()
    s.advance(x, v)
    assert all(old[k] != s.hashes()[k] for k in old)
    assert hidden_test(s, x[:5]) == 24
    witness(s, x, v)
    s.assert_frozen()


def test_exact_targets_and_candidate_support():
    p = fake()
    s = study(p)
    x, _ = sample(p)
    vis = torch.ones_like(x[:, :, 0], dtype=torch.bool)
    vis[:, 16:20] = False
    q = prices(x.numpy(), np.zeros(len(x)))[:, 16:20]
    for side in [1, -1]:
        y = targets(x, vis, side)
        line = (q[:, :, 1 if side > 0 else 2] - q[:, 0, :1]) / 200
        o, h, lo, c = q.transpose(2, 0, 1)
        local_stats = np.stack(
            [h - lo, abs(c - o), h - np.maximum(o, c), np.minimum(o, c) - lo], 2
        ).mean(1)
        np.testing.assert_allclose(y[:, 0], np.arcsinh(line), atol=1e-6)
        np.testing.assert_allclose(y[:, 1], np.arcsinh(local_stats / 100), atol=1e-6)
        a = scene(s.models, x, vis, side)
        assert a.key.shape == (len(x), 512, 10)
        assert not a.allowed[:, 8:28].any() and not a.allowed[:, 511].any()
        assert take(a.allowed, random_pool(a, 16, 10)).all()
        for j in routes(s, a, side, 43).values():
            assert (take(a.allowed, j.clamp_min(0)) | (j < 0)).all()
        assert local(a, torch.full((len(x),), -1)).abs().sum() == 0
        assert torch.equal(a.g, s.models[0].read(s.models[0](x, True))) is False


def test_no_selector_update_of_reader():
    p = fake()
    a, b = study(p), study(p)
    with torch.no_grad():
        for param in b.policy["active"].parameters():
            param.zero_()
    x, v = sample(p)
    # Deliberately swap selector initializations without changing any candidate or reader input.
    with torch.no_grad():
        for param in b.policy["active"].parameters():
            param.normal_(0, 0.1)
    a.advance(x, v)
    b.advance(x, v)
    assert a.hashes()["reader"] == b.hashes()["reader"]
    assert a.hashes()["fixed"] == b.hashes()["fixed"]
    assert a.hashes()["active"] != b.hashes()["active"]


def test_replay_and_corruption(tmp_path):
    p = fake()
    m = study(p)
    a = inputs(p)
    x, v = sample(p)
    m.advance(x, v)
    checkpoint(tmp_path, m, "key")
    b = restore(tmp_path, a, m.device, "key")
    b.advance(x, v)
    m.advance(x, v)
    assert b.hashes() == m.hashes() and b.log == m.log
    with pytest.raises(AssertionError):
        restore(tmp_path, a, m.device, "other")
    (tmp_path / "step-1.pt").write_bytes(b"bad")
    with pytest.raises(ValueError):
        restore(tmp_path, a, m.device, "key")


def test_arithmetic_and_balancing():
    p = fake()
    table = natural(p, 1)
    assert set(table[:, 4]) == set(range(4))
    good = np.isin(table[:, 4], [0, 3])
    out = cells(draws(p.block), table, dict(active=good, wrong=~good))
    assert out["advantage"]["wrong"] == [1.0, 1.0, 1.0]
    # Extra copies of one parent do not raise its vote.
    idx = np.r_[np.arange(len(good)), np.flatnonzero(table[:, 0] == 0)]
    out2 = cells(draws(p.block), table[idx], dict(active=good[idx], wrong=~good[idx]))
    assert out2 == out


def test_extraction_no_teacher_and_arms():
    p = fake()
    m = study(p)
    z = natural(p, 1)[:40]
    other = z.copy()
    other[:, 3:] = 0
    a, b = extract(m, p, z, 1), extract(m, p, other, 1)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert np.array_equal(a["extreme_index"], z[:, 3])
    assert (a["none"] == 0).all()
    keys, e = measure_mask(m, torch.tensor(p.q), torch.tensor(masking(p, 5)[:48]))
    assert keys[:4] == CFG["arms"]
    assert e.shape == (48, 2, len(keys)) and np.isfinite(e).all()


def test_arithmetic_and_scoring_flow():
    p = {"cal": fake(100, 58), "dev": fake(96, 19)}
    a = {}
    for name, panel in p.items():
        a[name + "_mask"] = masking(panel, 102)
        for side in [1, -1]:
            a[name + str(side)] = natural(panel, side)
        for k, far, down in WICK_GROUPS:
            a[name + "_" + k] = find_wicks(panel, far, 6000, down)
            assert len(np.unique(a[name + "_" + k][:, 4:])) == 3
    m = study(p["cal"])
    m.advance(*sample(p["cal"]))
    stats, raw = evaluate(m, p, a)
    assert stats["checks"] == decide(stats)
    assert stats["location"]["1"]["extreme_index"]["hit"] == 1
    assert raw["near_touch"].shape[1] == 4
    assert set(stats["wick"]["near"]["active"]["by_case"]) == {
        "touch",
        "strict",
        "strict_below",
    }
    assert raw["near_address"].shape[1] == 4 and raw["near_selected_index"].ndim == 1
    assert stats["mask"]["path"]["advantage"]["oracle_subset"][0] <= 1e-8


def test_archive_has_to_be_A(tmp_path):
    p = fake()
    v = inputs(p)
    files = {}

    def put(k, fn, val):
        path = tmp_path / k
        path.parent.mkdir(parents=True, exist_ok=True)
        fn(path, val)
        files[k] = path

    put("experiment/release.json", save, {"v": 4})
    source = {"release": sha(files["experiment/release.json"])}
    put("plan.json", save, dict(source=source, synthetic=False))
    token = sha(files["plan.json"])
    hashes = {"A": v["digest"]}
    trial = dict(
        step=4096,
        seed=103,
        hashes=hashes,
        initial=v["initial"],
        models={"A": v["model"], "B": None, "C": None, "D": None},
    )
    put("state/step-4096.pt", tensor_file, dict(token=token, trial=trial))
    put(
        "state/latest.json",
        save,
        dict(
            step=4096,
            token=token,
            file="step-4096.pt",
            **stamp(files["state/step-4096.pt"]),
        ),
    )
    put("state/expected.json", save, dict(seed=103, pilot=False, hashes=hashes))
    put("state/replay.pt", tensor_file, v["sample"])
    put("state/witness.npz", arrays, {k: m.numpy() for k, m in v["witness"].items()})
    put("manifest.json", save, {k: stamp(f) for k, f in files.items()})
    path = tmp_path / "sample.tar.gz"
    bundle(path, files)
    ref = dict(preflight_token=token, code=source)
    got = archive(path, 103, ref)
    frozen(got, torch.device("cpu"))
    with pytest.raises(AssertionError):
        archive(path, 104, ref)


def test_plan_and_restore(tmp_path):
    p = fake()
    parent = inputs(p)
    a = {"train": plan(103, 320)}
    ident = dict(release="synthetic")
    timing = dict(total_guarded=1, pilots=[{"seed": 103}, {"seed": 104}])
    save_plan(tmp_path, ident, {103: parent}, a, {}, timing)
    verify_plan(tmp_path, ident, {103: parent}, a, {})
    a["train"][0, 0, 0] += 1
    with pytest.raises(AssertionError):
        verify_plan(tmp_path, ident, {103: parent}, a, {})


def test_clean_export(tmp_path):
    if not (ROOT / "release.json").exists():
        pytest.skip("clean export runs after sealing")
    ident = dict(release=sha(ROOT / "release.json"))
    p = fake()
    m = study(p)
    par = inputs(p)
    token = save_plan(
        tmp_path, ident, {103: par}, {"test": plan(103, 320)}, {}, {}, True
    )
    x, v = sample(p)
    m.advance(x, v)
    f = tmp_path / "pilot"
    f.mkdir()
    checkpoint(f, m, token)
    export(
        tmp_path,
        f,
        tmp_path / "test.tar.gz",
        par,
        m,
        (x, v),
        pilot=True,
        synthetic=True,
    )


def test_decoy_uses_current_window_only():
    p = fake()
    model = study(p)
    x, v = sample(p)
    a = scene(model.models, x, v, 1)
    alt = x.clone()
    alt[1:] = 0
    b = scene(model.models, alt, v, 1)
    assert torch.equal(a.decoy[0], b.decoy[0])
    assert torch.equal(
        routes(model, a, 1, 33)["wrong_background"][0],
        routes(model, b, 1, 33)["wrong_background"][0],
    )


def test_gate_fails_if_position_is_enough():
    rivals = [
        "none",
        "extreme",
        "fixed",
        "untrained",
        "random",
        "address",
        "replacement",
        "wrong_background",
        "center_only",
        "fixed_shared",
        "initial_shared",
        "fixed_extreme",
        "fixed_fixed",
        "initial_untrained",
        "matched_random",
        "surroundings",
    ]
    a = {"advantage": {k: [0.04, 0.02, 0.06] for k in rivals}}
    b = dict(active=dict(both=0.8, stable=0.99, false_flip=0), none=dict(both=0.2))
    metrics = dict(
        mask=dict(path=a, shape=a),
        transfer={"1": a, "-1": a},
        wick={k: b for k, _, _ in WICK_GROUPS},
    )
    assert decide(metrics)["mechanism_supported"]
    a["advantage"]["address"][1] = 0
    assert not decide(metrics)["mechanism_supported"]


def test_state_does_not_change_across_updates():
    p = fake()
    model = study(p)
    x, v = sample(p)
    a = witness(model, x, v)
    for _ in range(3):
        model.advance(x, v)
    b = witness(model, x, v)
    for k in ("record", "context", "delta"):
        assert torch.equal(a[k], b[k])


def test_serialized_mask_cannot_reuse_intact_record_bits():
    from src.inference import record, recall

    p = fake()
    m = study(p)
    price = np.exp(p.grid[0, 0, :512] / 1e6)
    original, _ = record(m.models[0], price)
    price[128:160] *= 1.05
    altered, _ = record(m.models[0], price)
    assert original != altered
    a, b = [recall(m, z, hole=(128, 32)) for z in (original, altered)]
    assert a["address"] == b["address"]
    assert all(torch.equal(a[k], b[k]) for k in ["background", "local", "estimate"])
    assert "estimate" not in recall(m, original)


def test_matched_donor_and_neighbor_control():
    from src.history import placebo, swap_surroundings
    from src.probes import inputs as pairs

    p = fake()
    m = study(p)
    x, v = sample(p)
    s = scene(m.models, x, v, 1)
    i = random_pool(s, 1, 44)[:, 0]
    i[0] = -1
    j = placebo(s, i, 91)
    assert torch.equal(j, placebo(s, i, 91)) and j[0] == -1
    assert take(s.allowed, j.clamp_min(0))[1:].all() and ((i - j).abs()[1:] > 16).all()
    src, donor = local(s, i), local(s, j)
    out = swap_surroundings(src, donor)
    assert torch.equal(out[:, :16], donor[:, :16]) and torch.equal(
        out[:, 16:20], src[:, 16:20]
    )
    assert torch.equal(out[:, 20:24], donor[:, 20:24]) and torch.equal(
        out[:, 24:], src[:, 24:]
    )
    assert not torch.equal(src, out) and not out[0].any()
    z = natural(p, 1)[:40]
    table = extract(m, p, z, 1)
    bank = pairs(table)
    assert np.array_equal(
        bank["surroundings"][1],
        swap_surroundings(
            torch.tensor(table["active"]), torch.tensor(table["matched_random"])
        ).numpy(),
    )
    for k in [
        "fixed_fixed",
        "initial_untrained",
        "fixed_extreme",
        "fixed_none",
        "initial_random",
    ]:
        assert bank[k][0].shape == bank[k][1].shape == (len(z), 32)
