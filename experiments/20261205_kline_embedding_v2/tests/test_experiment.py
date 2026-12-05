import copy
import json

import numpy as np
import pytest
import torch

from src import data, evaluation, train, training
from src.assets import load_checkpoint, save_checkpoint
from src.dataset import Corpus, make_shard
from src.model import Embedding
from src.sampling import TrainingCorpus
from src.views import blank_stats, sample

torch.set_num_threads(1)
CPU = torch.device("cpu")


def synthetic(path, change=False):
    times = int(np.datetime64("2022-07-04T21:00", "m").astype(int)) + np.arange(330)
    k = np.arange(len(times))
    close = 100 + 0.008 * k + 0.05 * np.sin(0.61 * k)
    close[1::6] = close[:-1:6]
    op = np.r_[close[0], close[:-1]] + 0.006 * np.cos(k)
    bars = np.column_stack(
        (
            op,
            np.maximum(op, close) + 0.02,
            np.minimum(op, close) - 0.03,
            close,
            k % 17,
            k + 400,
            k + 403,
        )
    )
    if change:
        for i in (248, 268):
            bars[i : i + 8, :4] *= 1.031
            bars[i : i + 8, 4:] += 33
    path.mkdir()
    groups, _ = make_shard(
        path / "s0000",
        dict(id=0, product="ag", contract="SHFE.ag202312", symbol="SHFE.ag2312"),
        times,
        bars,
        times,
        np.unique(times // 1440),
        np.ones_like(np.unique(times // 1440)),
    )
    (path / "catalogue.json").write_text(json.dumps({"groups": groups}))
    return TrainingCorpus(Corpus(path), {"0": 0.01})


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return synthetic(tmp_path_factory.mktemp("synthetic") / "cache")


def small(arm):
    return Embedding(arm, blank_stats(), 42, width=48, heads=4, cue=16, read_width=32)


def tensors():
    return training.device_stats(
        blank_stats(), {"turn_class_weights": [1, 1, 1], "price_scale": 0.005}, CPU
    )


def test_actual_mask_removes_all_routes(tmp_path, corpus):
    other = synthetic(tmp_path / "changed", True)
    inputs = []
    for cc in (corpus, other):
        sh = cc.shard(0)
        s = sample(sh, 290, blank_stats(), (248, 268))
        inputs.append(data.make_input(s, sh, 290))
    for k in inputs[0]:
        np.testing.assert_array_equal(inputs[0][k], inputs[1][k])
    m = small("moe")
    with torch.no_grad():
        z1, _ = m.encode(data.tensor_batch([inputs[0]], CPU))
        z2, _ = m.encode(data.tensor_batch([inputs[1]], CPU))
    torch.testing.assert_close(z1, z2, rtol=0, atol=0)


@pytest.mark.parametrize("arm", ["dense", "moe"])
def test_single_state_and_no_future_to_early_slots(arm, corpus):
    sh = corpus.shard(0)
    s = sample(sh, 290, blank_stats())
    x = data.make_input(s, sh, 290)
    perturbed = copy.deepcopy(x)
    later = x["geom"][:, 1] > -32
    perturbed["x"][later, :9] += 4
    m = small(arm).eval()
    with torch.no_grad():
        batch = data.tensor_batch([x, perturbed], CPU)
        z, _ = m.encode(batch)
        assert z.shape == (2, 768) and z.dtype == torch.float32
        torch.testing.assert_close(
            z[0, 384 : 384 + 8 * 24], z[1, 384 : 384 + 8 * 24], atol=1e-6, rtol=1e-5
        )
        q = batch["query"].clone()
        anchor = torch.full((2,), s.anchor, dtype=torch.float64)
        pred = m.prices(z, q, anchor)
        del batch
        restored = torch.from_numpy(z.numpy().copy())
        torch.testing.assert_close(pred, m.prices(restored, q, anchor), rtol=0, atol=0)
        o, h, l, c = pred.unbind(-1)
        assert (h >= torch.maximum(o, c)).all() and (l <= torch.minimum(o, c)).all()
        u = torch.log(c / anchor[:, None]).reshape(2, 4, 16)
        f = z[:, :20].reshape(2, 4, 5).flip(1).double()
        ok = f[:, :, 4] > 0
        assert ok.any()
        torch.testing.assert_close(
            (u @ m.basis)[ok], f[:, :, :2][ok], atol=1e-8, rtol=1e-6
        )


def test_every_task_update_and_resume(corpus, tmp_path):
    stats = blank_stats()
    items, signature = training.draw_step(corpus, stats, 42, 1, count=3)
    assert all(len(v) == 3 for v in items.values())
    assert all(s.hidden.sum() == 16 for s in items["mask"])
    assert all(s.other is not None for k in ("delta", "similar") for s in items[k])
    dense, moe = small("dense"), small("moe")
    for n, p in dense.named_parameters():
        other = dict(moe.named_parameters()).get(n)
        if other is not None and p.shape == other.shape:
            torch.testing.assert_close(p, other, rtol=0, atol=0)
    opt = training.make_optimizer(moe)
    cfg = {**train.CFG, "steps": 8}
    report = training.update(moe, opt, items, tensors(), 1, cfg, 1, CPU)
    assert np.isfinite(report["parts"]).all() and all(x > 0 for x in report["parts"])
    assert train.audit_gradients(moe, report["load"])["delta"] > 0
    saved = tmp_path / "run"
    save_checkpoint(saved, moe, opt, 1, {"chain": signature}, "id")
    clone = small("moe")
    opt2 = training.make_optimizer(clone)
    assert load_checkpoint(saved, "last", clone, opt2, "id") == (
        1,
        {"chain": signature},
    )
    items, _ = training.draw_step(corpus, stats, 42, 2, count=3)
    for net, optimizer in ((clone, opt2), (moe, opt)):
        training.update(net, optimizer, items, tensors(), 2, cfg, 2, CPU)
    for a, b in zip(clone.parameters(), moe.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_decision_uses_joint_weeks_and_protections():
    base = copy.deepcopy(train.REF["scores"]["42"])
    improved = copy.deepcopy(base)
    improved["four_hits"] += 2000
    improved["interior"]["hits"] += 600
    for w, row in improved["interior"]["weekly"].items():
        if row[0] >= 40:
            row[1] += 1
            improved["four_by_week"][w][1] += 1
    assert evaluation.compare(improved, base, train.CFG)["pass"]
    improved["interior"]["false"] += 600
    assert not evaluation.compare(improved, base, train.CFG)["pass"]
    assert not evaluation.compare(base, base, train.CFG)["pass"]


def test_microbatch_does_not_change_similarity_objective(corpus):
    items, _ = training.draw_step(corpus, blank_stats(), 42, 1, count=3)
    results = []
    for micro in (1, 3):
        m = small("dense")
        report = training.update(
            m, training.make_optimizer(m), items, tensors(), 1, train.CFG, micro, CPU
        )
        results.append(
            (report, m.semantic.weight.grad.clone(), m.dynamic.weight.grad.clone())
        )
    assert results[0][0]["loss"] == pytest.approx(results[1][0]["loss"], rel=1e-5)
    for a, b in zip(results[0][1:], results[1][1:]):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=2e-4)


@pytest.mark.parametrize("arm", ["dense", "moe"])
def test_production_dimensions_on_synthetic_bars(corpus, arm):
    sh = corpus.shard(0)
    stats = blank_stats()
    s = sample(sh, 270, stats)
    b = data.tensor_batch([data.make_input(s, sh, 270)], CPU)
    np.testing.assert_array_equal(b["query"][0].numpy(), s.query[data.minute_rows(s)])
    m = Embedding(arm, stats, 43)
    z, route = m.encode(b)
    logs, _ = m.decode(z, b["query"])
    assert z.shape == (1, 768) and logs.shape == (1, 64, 4)
    assert z.numel() * z.element_size() == 3072
    loss = logs.square().mean() + 0.01 * z[:, 160:].square().mean()
    loss.backward()
    assert torch.isfinite(m.stem.weight.grad).all() and m.stem.weight.grad.norm() > 0


def test_fixed_candle_gallery(tmp_path):
    from xml.etree.ElementTree import parse
    from src.gallery import write_gallery

    prices = np.tile([100.0, 101.0, 99.0, 100.5], (256, 64, 1))
    values = {k: prices for k in ("truth", "dense-42", "dense-43", "moe-42", "moe-43")}
    values.update(
        source=np.arange(256),
        row=np.arange(256),
        tick=np.ones(256),
        wall=np.tile(np.arange(64), (256, 1)),
    )
    out = tmp_path / "sample.svg"
    write_gallery(out, values)
    root = parse(out).getroot()
    assert len(root.findall("{*}rect")) == 2 * 5 * 64 + 1
    text = " ".join(root.itertext())
    assert "Panel #256" in text and "Panel #1 " in text


@pytest.mark.parametrize("arm", ["dense", "moe"])
def test_bfloat16_trunk_keeps_public_state_and_quotes_in_precision(arm, corpus):
    sh = corpus.shard(0)
    s = sample(sh, 290, blank_stats())
    x = data.tensor_batch([data.make_input(s, sh, 290)], CPU)
    m = small(arm)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z, _ = m.encode(x)
        quotes = m.prices(z, x["query"], torch.tensor([s.anchor], dtype=torch.float64))
        loss = quotes.mean()
    loss.backward()
    assert z.dtype == torch.float32 and quotes.dtype == torch.float64
    assert m.layers[0].bias.weight.grad.isfinite().all()
