from types import SimpleNamespace
import numpy as np
import torch
import pytest
from src.train import (
    initialize,
    align,
    apply_start,
    certify,
    FOLDS,
    backward,
    update,
    fingerprint,
    rate,
)
from src.inference import read_batch, matrices
from src.preflight import check_lengths, path_check
from src.model import relative
from src.storage import checkpoint, resume, proof
from src.replay import replay
from src.public import encode, recover
from src.price import monitor
from src.batches import chunks

CPU = torch.device("cpu")
torch.set_num_threads(3)


def synth(n):
    rng = np.random.default_rng(112)
    x = rng.integers(-4, 5, (n, 513, 2)).astype(float) + 1100
    q = np.stack([x[:, :, 0], x.max(2) + 2, x.min(2) - 3, x[:, :, 1]], 2)
    tape = np.column_stack([np.arange(n * 513), q.reshape(-1, 4) * 1e4]).astype("<i8")
    data = SimpleNamespace(
        tape=tape,
        full={("train", 1): list(range(4))},
        arrays=lambda rows: (q[rows, :512], np.ones(len(rows))),
    )
    return q, data


def test_model_and_bytes():
    path_check(CPU)
    net, opt = initialize(873, CPU)
    q, _ = synth(6)
    check_lengths(net, q[:, :512])
    for n in (1, 17, 512):
        r = encode(net, q[0, :n])
        assert len(r) == 16384
        assert np.frombuffer(r, "<f4")[0] == n
        assert np.array_equal(recover(net, r), read_batch(net, q[:1, :n])["model"][0])
    with torch.no_grad():
        for p in net.encoder.parameters():
            p.fill_(float("nan"))
        assert np.isfinite(recover(net, r)).all()
    with pytest.raises(ValueError):
        recover(net, b"")


def test_alignment():
    q, data = synth(96)
    net, opt = initialize(873, CPU)
    rows = np.column_stack([np.arange(96) * 513, np.full(96, 512), np.zeros(96, int)])
    before = fingerprint(net)
    mats, trace = align(net, data, rows)
    assert before == fingerprint(net)
    diff = certify(873, CPU, mats)
    assert diff["different"] == list(FOLDS) and before == diff["init"]["A"]
    assert all(0.5 <= a["energy"] <= 1.00001 for a in trace)
    assert apply_start(net, opt, "B", mats) == diff["init"]["B"]
    check_lengths(net, q[:6, :512])
    log = update(net, opt, data, rows[:1], 512, 1, True)
    assert log["fields"] == 3583
    assert all(p.grad.abs().sum() > 0 for p in net.joint.fold)
    with pytest.raises(ValueError):
        apply_start(net, opt, "A", mats)


def test_gradient_against_unsplit_reference():
    _, d = synth(4)
    net, _ = initialize(874, CPU)
    rows = np.array([[0, 13, 0], [513, 16, 0], [1026, 15, 0], [1539, 16, 0]])
    value = backward(net, d, rows, 512)
    grads = [p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    [(q, n, _)] = list(chunks(d.tape, rows, 4096))
    x, m, _, _ = relative(torch.from_numpy(q), torch.from_numpy(n))
    factors = net.joint.matrices()
    y = net.decode(net.joint.pack(net.hidden(x, m), factors), factors, m)
    target = sum(
        (
            (a - b).abs().sum()
            + ((a[:, 1:] - a[:, :1]) - (b[:, 1:] - b[:, :1])).abs().sum()
        )
        for a, b in zip(
            [y[i, -k:] for i, k in enumerate(n)], [x[i, -k:] for i, k in enumerate(n)]
        )
    ) / (7 * n.sum() - len(n))
    target.backward()
    torch.testing.assert_close(value.sum(), target.detach())
    err = sum((p.grad - g).square().sum() for p, g in zip(net.parameters(), grads))
    assert float((err / sum(g.square().sum() for g in grads)).sqrt()) < 0.002
    assert rate(512) == 0.00025 and rate(17661) == 0.00025 * 0.05


def test_resume_and_rollback(tmp_path, monkeypatch):
    _, data = synth(4)
    net, opt = initialize(873, CPU)
    rows = np.array([[0, 1, 0], [513, 15, 0]])
    log = update(net, opt, data, rows, 512, 1, True)
    path = checkpoint(tmp_path, net, opt, 873, "A", 1, [log])
    monkeypatch.setattr("src.storage.fresh", lambda f, p: replay(f, p, CPU))
    proof(net, opt, path, data, CPU, 873, 512, rows)
    with pytest.raises(ValueError):
        resume(tmp_path, net, opt, 873, "B")
    assert resume(tmp_path, net, opt, 873, "A") == (1, [log])
    assert update(net, opt, data, rows, 512, 2)["step"] == 2


def test_curve_and_cache():
    net, opt = initialize(874, CPU)
    q, data = synth(1)
    m = matrices(net)
    update(net, opt, data, np.array([[0, 16, 0]]), 512, 1, True)
    assert matrices(net) is not m
    curve = monitor(net, (q, np.ones(1), [0]), 1)
    assert len(curve["views"]) == 7 and len(curve["balanced"]["layers"][0]) == 9
