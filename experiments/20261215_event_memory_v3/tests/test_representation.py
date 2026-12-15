from itertools import combinations

import numpy as np
import torch
from src.diagnostics import interventions, isolation, question_checks
from src.geometry import aggregate, fractions, normalized, shape_facts, split
from src.inference import decode, encode, search
from src.loss import losses, rank_term, windows
from src.model import Network, mix_pool, order_pool
from src.train import create, feed, fingerprint, recover, snapshot, update

from .synthetic import Stub

cpu = torch.device("cpu")
torch.set_num_threads(3)


def test_order_is_strict_and_matches_exhaustive():
    z = torch.rand(
        (3, 7, 4, 3), generator=torch.Generator().manual_seed(99), requires_grad=True
    )
    out = order_pool(z)
    expected = []
    for seq in [(0,), (1,), (2,), (0, 1), (1, 2), (0, 1, 2)]:
        expected.append(
            torch.stack(
                [
                    torch.stack(
                        [z[:, i, :, k] for i, k in zip(inds, seq, strict=True)]
                    ).amin(0)
                    for inds in combinations(range(7), len(seq))
                ]
            ).amax(0)
        )
    torch.testing.assert_close(out, torch.stack(expected, -1))
    out.sum().backward()
    assert torch.isfinite(z.grad).all() and z.grad.count_nonzero()
    p = torch.eye(3)[None, :, None]
    assert order_pool(p)[0, 0, -1] == 1 and order_pool(p.flip(1))[0, 0, -1] == 0
    p = torch.zeros_like(p)
    p[:, 1] = 1
    assert order_pool(p)[0, 0, -1] == 0


def test_reverse_only_changes_evidence():
    s = torch.eye(3)[None, :, None]
    v = torch.randn(1, 3, 1, 6)
    a = mix_pool(s, v, True, False)
    b = mix_pool(s, v, True, True)
    torch.testing.assert_close(a[:, :, :3], b[:, :, :3])
    assert a[0, 0, -1] > b[0, 0, -1]
    torch.testing.assert_close(mix_pool(s, v, False, True), mix_pool(s, v, False))


def test_perfect_inverse_all_nine_levels_gap_and_flat():
    x, _ = windows(Stub.m, [(0, 0), (1, 0)], cpu)
    x[0] = 500.0
    x[1, 250, 0] = x[1, 250, 1]
    a = x
    levels = []
    while a.size(1) > 1:
        t, ok = fractions(a[:, ::2], a[:, 1::2])
        assert not ok[0].any()
        levels.append(t)
        a = aggregate(a.unflatten(1, (-1, 2)))
    for t in reversed(levels):
        b = split(a, t)
        torch.testing.assert_close(aggregate(b.unflatten(1, (-1, 2))), a)
        a = b
    torch.testing.assert_close(a, x, atol=1e-8, rtol=0)
    assert torch.isfinite(shape_facts(x)[0]).all()
    assert not normalized(x)[0][:, 0, 4:].any()


def test_shared_parameters_and_independent_suffix():
    for seed in (42, 43):
        a, b = [create(arm, seed, cpu)[0] for arm in ("rank", "event")]
        assert fingerprint(a)["common"] == fingerprint(b)["common"]
        assert fingerprint(a)["parameters"] + 2700 * 193 == fingerprint(b)["parameters"]
        for key, v in a.state_dict().items():
            torch.testing.assert_close(v, b.state_dict()[key], atol=0, rtol=0)
    assert isolation(b, Stub(), cpu)["prefix_excluded"]
    val = interventions(b, Stub(), cpu)
    assert val["flatten_eight_bars"]["400"][0] < 1.0e-6
    assert max(val["remove_evidence"]) > 0
    assert b.encoder.arm == "event"


def test_end_to_end_legal_ohlc_uses_serialized_state():
    net = Network("rank").eval()
    rows = [(1, 0), (7, 0)]
    with torch.no_grad():
        z = encode(net.encoder, Stub.m, rows, cpu)
        assert z.dtype == np.float16 and z.nbytes == 2 * 16384
        assert np.max(np.abs(search(z[:, -3], z[:, -3]).diagonal())) < 1e-5
        anchor = np.array([100.0, 500.0])
        y = decode(net.decoder, z, anchor, cpu)
        o, h, low, c = np.moveaxis(y, -1, 0)
        np.testing.assert_allclose(o[:, 0], anchor, atol=1.0e-5)
        assert (h >= np.maximum(o, c) - 1.0e-5).all() and (
            low <= np.minimum(o, c) + 1.0e-5
        ).all()
        d = question_checks(net, Stub.m, rows, 1, z, cpu)
        assert np.isfinite(list(d.values())).all()
        _, levels, _ = net.decoder(torch.tensor(z).float())
        for a, b in zip(levels[:-1], levels[1:], strict=True):
            torch.testing.assert_close(aggregate(b.unflatten(1, (-1, 2))), a)


def test_reference_order_direction_and_degenerate_ties():
    d = torch.tensor([[[0.0, 1.0, 2.0], [1.0, 0.0, 4.0], [2.0, 4.0, 0.0]]])
    a, t = rank_term(d, d, 0.1)
    b, _ = rank_term(-d, d, 0.1)
    assert a / t < b / t and t == 3
    n, m = rank_term(d, torch.zeros_like(d), 0.1)
    assert n == 0 and m == 0


def test_small_gradient_cache_and_recover(tmp_path):
    # A memory-limited split must retain all cross-sample comparisons.
    sam = Stub()
    net, opt = create("event", 42, cpu)
    cal = dict(scales=[1.0, 1.0, 1.0])
    addr, sizes = sam.draw(1)
    with torch.no_grad():
        x, _ = windows(sam.m, addr, cpu)
        target = losses(
            net, torch.cat([feed(net, u, cpu) for u in x.split(8)]), x, sizes
        )
    from src.train import monitor

    m = monitor(net, sam, cpu)
    assert set(m["by_period"]) == set(m["single_by_period"])
    assert "1" in m["by_period"] and "15" in m["by_period"]
    rec, _ = update(net, opt, sam, 1, 4, cal, cpu, True)
    np.testing.assert_allclose(rec["loss"], target.numpy(), atol=1.0e-6)
    assert (
        len(rec["score_gradient_coverage"]) == 6
        and min(rec["score_gradient_coverage"]) > 0
    )
    assert all(g > 0 for g in np.diag(rec["weighted_gram"]))
    assert np.isclose(rec["loss"][2], np.mean(rec["price_single_full"]))
    pg = rec["price_gradients"]
    assert min(pg["full_root"], pg["single_root"], pg["full_local"]) > 0
    assert abs(pg["cosine_on_root"]) <= 1.00001
    snapshot(tmp_path, net, opt, dict(test=True), 1, "toy")
    after = fingerprint(net)
    del net, opt
    other, other_opt = create("event", 43, cpu)
    record = recover(tmp_path, other, other_opt, dict(test=True), cpu)
    assert record["step"] == 1 and fingerprint(other) == after
