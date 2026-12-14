from pathlib import Path
import torch
import json
import pytest
from src.layout import Anchored, parts, origins, detail_index
from src.model import Memory
from src.data import generate, window
from src.metrics import turns, rolling
from src.run import (
    calibrate,
    evaluate,
    fingerprint,
    tensor_digest,
    sha,
    load_parent,
    old_check,
    score,
)

D = json.loads((Path(__file__).parents[1] / "configs/design.json").read_text())
torch.set_num_threads(2)


def model(mode="split"):
    torch.manual_seed(9030)
    net = Memory(mode, 64)
    for p in net.parameters():
        p.data.add_(torch.randn_like(p) * 0.01)
    return net.eval().requires_grad_(False)


def test_all_phases_exact_cover_without_outside():
    s = origins(3001, 1008)
    assert torch.equal(s[:504].sort().values, torch.arange(504))
    full, rest = parts(s)
    joined = torch.cat([full, *rest], 1)
    assert torch.equal(joined.sort(1).values, torch.arange(511).expand(len(s), 511))
    for part, width in zip([full[:, ::8], *rest], [8, 4, 2, 1], strict=True):
        assert not ((s + 1 + part[:, 0]) % width).any()
    assert (full.diff(dim=1) == 1).all()
    assert torch.equal(full[:, 0], 7 - s % 8)
    assert torch.equal(510 - full[:, -1], s % 8)


@pytest.mark.parametrize("mode", ["plain", "split"])
@pytest.mark.parametrize("ada", [True, False])
def test_state_only_decoding(mode, ada):
    net = model(mode)
    anchor = Anchored(net, ada)
    x = window(generate(913, 1, 504, "mix"))
    s = origins(7212, 504)
    z = anchor.encode(x, s + 504 * 17)
    assert torch.equal(z, anchor.encode(x, s))
    assert z.shape == (504, 192) and z.dtype == torch.float32
    h, mask, pos, tail = anchor.parse(z)
    assert (mask.sum((1, 2)) == 59).all() and (mask[:, :, 0] >= mask[:, :, 1]).all()
    assert torch.allclose(h[:, :, :2], z[:, 1:127].reshape(-1, 63, 2))
    assert not tail.gather(1, pos).any()
    if mode == "split":
        assert torch.allclose(
            h[:, :, 0] * 8**0.5, x.gather(1, pos).reshape(-1, 63, 8).sum(-1), atol=4e-6
        )
    y = anchor.decode(z)
    x.zero_()
    before = fingerprint(net)
    other = model(mode)
    assert fingerprint(other) == before
    assert torch.equal(y, Anchored(other, ada).decode(z.clone()))
    assert torch.allclose(y[:1], anchor.decode(z[:1]), atol=3e-6)
    z[0, 0] = 0.013
    with pytest.raises(ValueError):
        anchor.decode(z)
    with pytest.raises(ValueError):
        anchor.decode(z[:, :191])


def test_boundaries_are_local():
    net = model()
    s = torch.arange(504)
    x = torch.randn(len(s), 511)
    full, sm = parts(s)
    anchor = Anchored(net, True)
    z = anchor.encode(x, s)
    y = anchor.decode(z)
    for h in sm[1:]:
        assert torch.allclose(y.gather(1, h), x.gather(1, h), atol=2e-6)
    y4 = y.gather(1, sm[0])
    x4 = x.gather(1, sm[0])
    assert torch.allclose(y4.sum(1), x4.sum(1), atol=2e-6)
    mutate = x.scatter(1, torch.cat(sm, 1), torch.zeros(len(s), 7))
    assert torch.equal(anchor.encode(mutate, s)[:, :186], z[:, :186])


def test_grid_has_same_absolute_slots():
    n = 504
    base = torch.randn(n, 63, 2)
    s = torch.arange(n)
    mask = []
    for j in [0, 1]:
        slot = detail_index(model(), base, s + j, False)
        mask.append(torch.zeros(n, 63).scatter(1, slot // 2, 1))
    assert torch.equal(mask[0][s % 8 != 7], mask[1][s % 8 != 7])
    assert torch.equal(mask[0][s % 8 == 7, 1:], mask[1][s % 8 == 7, :-1])


def test_overlap_and_causality():
    y = generate(9121, 1, 10, "held", 576)
    labels = [turns(window(y, i).double()) for i in range(17)]
    truth = torch.stack(labels)
    far = turns(window(y, 64).double())
    v = rolling(labels, truth, far)
    assert v["adjacent"] == 0 and v["far"] == 0 and v["f1"] == 1
    net = Anchored(model(), True)
    phase = torch.arange(10)
    z = net.encode(window(y), phase)
    y[:, 512:] += 123.0
    assert torch.equal(z, net.encode(window(y), phase))
    assert torch.equal(phase, ((z[:, 0] + 1) * 256).long())


def test_tiny_restore_and_direct_bridge(tmp_path):
    net = model()
    path = tmp_path / "tiny.pt"
    torch.save(
        dict(name="42-split", model=net.state_dict(), steps=D["steps"], readers={}),
        path,
    )
    meta = dict(weights=sha(path), final=fingerprint(net))
    new, _ = load_parent(path, "42-split", meta, D)
    with pytest.raises(ValueError):
        load_parent(path, "42-split", dict(meta, weights="wrong"), D)
    x = window(generate(912, 0, 24, "variable"))
    z = new.encode(x, False)
    y = new.decode(z, False)
    readers = {
        "fixed": (
            torch.zeros(192, 511, dtype=torch.double),
            torch.zeros(511, dtype=torch.double),
        )
    }
    replay = dict(
        fixed=dict(
            state_digest=tensor_digest(z),
            result_digest=tensor_digest(y, torch.zeros_like(y, dtype=torch.double)),
            f1=score(y, x)[0]["f1"],
        )
    )
    old_check(new, readers, dict(replay=replay), dict(D, previous=[912, 24]))
    c = Anchored(new, True)
    h = calibrate(c, generate(1999, 0, 96, "mix"), origins(901, 96), D)
    small = dict(D, streams={"variable": 9499}, n=28, slide=16, boot=50)
    a = evaluate(c, h, small)
    assert json.loads(json.dumps(a, allow_nan=False)) == evaluate(c, h, small)
    assert "addressed" in a["variable"]["anchor"]


@pytest.mark.parametrize("col", [0, 7, 8, 500, 501, 502, 507, 508])
def test_changed_position_contributes_once(col):
    # Two windows sharing 509 centers. Only the selected common center changes.
    first = torch.zeros(3, 510)
    second = first.clone()
    second[:, col] = 1
    row = rolling([first, second], torch.stack([first, second]), first)
    assert row["first"] == (1 / 8 if col < 8 else 0)
    assert row["last"] == (1 / 8 if col >= 501 else 0)
    assert row["interior"] == (1 / 493 if 8 <= col < 501 else 0)
    assert row["adjacent"] == pytest.approx(1 / 509)
    assert row["adjacent"] * 509 == pytest.approx(
        row["first"] * 8 + row["last"] * 8 + row["interior"] * 493
    )


def test_independent_physical_counter():
    # The terminal center added at every slide and the dropped one are excluded.
    g = torch.Generator().manual_seed(81771)
    labs = [torch.randint(-1, 2, (6, 510), generator=g) for _ in range(17)]
    row = rolling(labs, torch.stack(labs), labs[0])
    earliest = latest = all_count = 0
    for t in range(1, 17):
        for i in range(509):
            diff = int((labs[t][:, i] != labs[t - 1][:, i + 1]).sum())
            all_count += diff
            if i <= 7:
                earliest += diff
            if i >= 501:
                latest += diff
    assert row["first"] == earliest / (6 * 16 * 8)
    assert row["last"] == latest / (6 * 16 * 8)
    assert row["adjacent"] == all_count / (6 * 16 * 509)
