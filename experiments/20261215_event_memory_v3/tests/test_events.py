import numpy as np
import torch
from src.challenges import challenge
from src.events import HEAD, event_terms, interval_targets, record, targets
from src.loss import facts, losses
from src.panel import labels
from src.train import create

from .synthetic_learning import pairs


def opposing_examples():
    c = np.full((2, 512), 1004.0, dtype="f8")
    s = c[:, -64:]
    s[:, 1:] = 1006
    s[:, [4, 5, 20, 21]] = 1008
    s[0, 6] = 1008
    s[1, 22] = 1008
    o = np.column_stack((c[:, 0], c[:, :-1]))
    x = np.stack([o, np.maximum(o, c), np.minimum(o, c), c], -1)
    x[:, -64, 1] = 1008
    x[:, -64 + 27, 2] = 1000
    x[:, -64 + 29, 1] = 1010
    return x


def test_old_blind_spot_forces_different_gradient_on_delivered_row():
    x = opposing_examples()
    np.testing.assert_array_equal(labels(x[:, -64:])["acceptance"], [1, 0])
    u = torch.tensor(np.log(x) * 1.0e4)
    assert all(torch.equal(v[0], v[1]) for v in facts(u))
    path, first, dwell, visits, envelope, runs = targets(u)
    assert not torch.equal(runs[0, -3], runs[1, -3])
    assert (dwell[0, -3] != dwell[1, -3]).any() and (path[0, -3] != path[1, -3]).any()
    net, _ = create("event", 42, torch.device("cpu"))
    same = torch.zeros((2, 32, 256), requires_grad=True)
    terms = event_terms(net.events, same, u, [1])
    grad = torch.autograd.grad(terms.mean(), same)[0]
    assert torch.dist(grad[0, -3, :192], grad[1, -3, :192]) > 1.0e-7
    assert grad[..., 192:].count_nonzero() == 0
    assert torch.equal(grad[0, -4], grad[1, -4])


def test_count_does_not_reset_or_duplicate_when_segment_crosses_checkpoint():
    # First visit is already active, one continued visit across a boundary and a second later visit.
    v = torch.zeros(1, 64, 1, dtype=torch.bool)
    v[:, :7] = True
    v[:, 10:14] = True
    _, a, b = record(v, v)
    digits = a.unflatten(1, (16, 3))
    np.testing.assert_allclose(digits[0, :4, 0], [1.0, 0.75, 0.5, 0.5])
    np.testing.assert_allclose(
        np.expm1(digits[0, :4, 1].numpy() * np.log(65)),
        [4.0, 0.0, 2.0, 0.0],
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.expm1(digits[0, :4, 2].numpy() * np.log(65)),
        [4.0, 7.0, 7.0, 7.0],
        atol=1.0e-5,
    )
    counts = b.unflatten(1, (16, 2))[0]
    np.testing.assert_allclose(
        np.expm1(counts[:4, 0].numpy() * np.log(65)), [1.0, 1.0, 2.0, 2.0], atol=1.0e-5
    )
    np.testing.assert_allclose(counts[:4, 1], [1.0, 0.0, 1.0, 0.0])


def test_counter_matches_simple_loop_for_all_lengths():
    rng = np.random.default_rng(923)
    for n in (16, 32, 64, 128, 256, 512):
        x = rng.random(n) < 0.45
        a = torch.from_numpy(x)[None, :, None]
        _, y, z = record(a, a)
        length = visits = longest = 0
        counts = []
        maxima = []
        for i, on in enumerate(x):
            visits += int(on and length == 0)
            length = length + 1 if on else 0
            longest = max(longest, length)
            if (i + 1) % (n // 16) == 0:
                counts.append(visits)
                maxima.append(longest)
        np.testing.assert_allclose(
            y[0, 2::3], np.log1p(maxima) / np.log1p(n), atol=1.0e-6
        )
        np.testing.assert_allclose(
            z[0, ::2], np.log1p(counts) / np.log1p(n), atol=1.0e-6
        )


def test_path_shift_scale_and_ramp_residual():
    x = pairs(152, n=2)
    a = interval_targets(x)
    b = interval_targets(x * 2 + 500)
    c = interval_targets(x + torch.arange(64, dtype=torch.float64)[None, :, None] * 3)
    for v, u, w, d in zip(a[:4], b[:4], c[:4], HEAD[:4], strict=True):
        torch.testing.assert_close(v, u)
        torch.testing.assert_close(v[:, d:], w[:, d:])
    for length in (16, 32, 64, 128, 256, 512):
        y = interval_targets(torch.full((2, length, 4), 4.0))
        assert all(torch.isfinite(t).all() for t in y)


def test_event_training_has_no_distance_or_challenge_input(monkeypatch):
    from src import challenges, loss, panel

    def blocked(*args, **kwargs):
        raise AssertionError("Forbidden input")

    monkeypatch.setattr(loss, "geometry", blocked)
    monkeypatch.setattr(challenges, "challenge", blocked)
    monkeypatch.setattr(panel, "labels", blocked)
    net, _ = create("event", 42, torch.device("cpu"))
    x = torch.tensor(np.log(opposing_examples()) * 1e4)
    z = torch.randn(2, 32, 256, requires_grad=True)
    middle = losses(net, z, x, [1])[1]
    gradients = torch.autograd.grad(middle, z)[0]
    assert torch.isfinite(gradients).all()
    assert gradients[..., :192].norm(dim=-1).min() > 0
    assert gradients[..., 192:].count_nonzero() == 0


def test_three_questions_on_fresh_coordinates():
    for n in (64, 512):
        c = np.zeros((3, n))
        c[0, 1 : 1 + n // 2] = 0.25
        c[0, 1 + n // 2 : -1] = -0.25
        c[0, 5] = 0.4
        c[0, -5] = -0.4
        c[1] = -c[0]
        c[2, :-1] = np.where(np.arange(n - 1) % 2 == 0, 0.4, -0.4)
        x = np.stack([np.zeros_like(c), np.maximum(c, 0), np.minimum(c, 0), c], -1)
        t = challenge(np.exp(x))
        np.testing.assert_equal(t["order"], [1, 0, -1])
        np.testing.assert_equal(t["duration"], [1, 0, -1])
        np.testing.assert_equal(t["recurrence"], [0, 0, 1])


def test_sustained_exact_for_every_duration_and_direction():
    from src.events import DURATIONS, sustained

    gen = torch.Generator().manual_seed(921)
    for n in (16, 32, 64, 128, 256, 512):
        x = torch.randn((5, n), generator=gen)
        a = sustained(x)
        expected = []
        for u in DURATIONS:
            k = (u * n + 63) // 64
            for v in [x, -x]:
                expected.append(v.unfold(1, k, 1).amin(2).amax(1))
        torch.testing.assert_close(a, torch.stack(expected, 1))
        assert (a[:, 2:] <= a[:, :-2]).all()
    x = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 8,
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 8,
        ]
    )
    assert list(sustained(x)[:, 2]) == [0.0, 1.0]


def test_exact_response_increments_and_wrong_view_pairing():
    from src.events import answer_error, change_error, response_error

    a = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    b = a.flip(0) + 1
    truth = torch.cat([a, b])
    assert torch.equal(change_error(a + 7, b + 7, a, b), torch.zeros(2))
    assert (change_error(a, b, b, a) > 0).all()
    q = truth * 0.6
    torch.testing.assert_close(
        answer_error(q, truth),
        0.7 * response_error(q, truth) + 0.3 * change_error(q[:3], q[3:], a, b),
    )
    assert torch.isfinite(answer_error(q, torch.zeros_like(truth))).all()


def test_centering_penalizes_wrong_variation_and_zero_variance():
    from src.events import response_error

    actual = torch.tensor([[[1.0, -1.0]], [[-1.0, 1.0]]])
    assert response_error(actual, actual) < response_error(
        torch.zeros_like(actual), actual
    )
    assert response_error(torch.zeros_like(actual), actual) < response_error(
        -actual, actual
    )
    assert response_error(torch.ones_like(actual), torch.ones_like(actual)) == 0


def test_visit_order_respects_separate_runs_and_relocation():
    from src.events import episodes

    x = torch.full((3, 64, 4), 0.4, dtype=torch.float64)
    x[:, 0, 1] = 1.0
    x[:, -1, 2] = 0.0
    for j, (i, length) in enumerate(((4, 3), (5, 3), (4, 2))):
        x[j, i : i + length, :] = 0.75
        x[j, 28 : 28 + 5 - length, :] = 0.75
    v = episodes(x).reshape(3, 10, 8)
    # The upper visit moved intact. Its move lengthens the initial low spell by one bar.
    torch.testing.assert_close(v[0, :5], v[1, :5])
    torch.testing.assert_close(v[0, 6, 0], torch.tensor(4.0 / 59))
    torch.testing.assert_close(v[1, 6, 0], torch.tensor(5.0 / 59))
    torch.testing.assert_close(
        v[0, 3], torch.tensor([0.6, 0.4, 0.0, 0.0, 0.4, 0.6, 0.0, 0.0])
    )
    torch.testing.assert_close(
        v[2, 3], torch.tensor([0.4, 0.6, 0.0, 0.0, 0.6, 0.4, 0.0, 0.0])
    )
