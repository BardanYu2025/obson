import json
import numpy as np
import pytest
from src.witness import (
    flat_check,
    witness,
    features,
    quote,
    history,
    write,
    decode,
    interact,
)
from src.audit import panel, check
from src.coverage import count


def test_counts():
    c = count([1, 448, 511, 512, 513, 1024], 512)
    assert c["full"] == 1 + 2 + 513
    assert c["cold_before_first_full"] == 3 * 511
    assert c["nonoverlap_full"] == 4
    assert c["cold"] == c["only_in_short_segments"] + 3 * 511
    assert c["oldest64_pairs"] == sum(
        max(0, min(i, 512) - 448)
        for n in [1, 448, 511, 512, 513, 1024]
        for i in range(1, n + 1)
    )
    json.dumps(c, allow_nan=False)


def test_flat():
    f = flat_check(6)
    assert f["plain_rank"] == 8 and f["position_score_rank"] == 32
    assert f["max_vs_mean"] < 1.0e-10
    json.dumps(f)


@pytest.mark.parametrize("n", [1, 3, 12])
def test_read(n):
    p = history(53, n)
    frame = witness(211, 12, 53)
    q = features(p)
    np.testing.assert_allclose(quote(q, p[0, 0]), p, atol=1.0e-8, rtol=0)
    np.testing.assert_allclose(interact(interact(q, 1), -1), q, atol=1.0e-8, rtol=0)
    z = write(p, frame)
    assert len(z) == 55 and z[0] == n
    np.testing.assert_allclose(decode(z, frame), p, atol=1.0e-8, rtol=0)
    with pytest.raises(AssertionError):
        decode(z[1:], frame)
    z[0] = 0.0
    with pytest.raises(AssertionError):
        decode(z, frame)


def test_adjoint():
    p, v = witness(97, 9, 40)
    b = (p.T[:, :, None] * v[:, None, :]).reshape(40, 36)
    np.testing.assert_allclose(b.T @ b, np.eye(36), atol=1.0e-10, rtol=0)


def test_checks():
    r = panel(75, 16, 91)
    assert all(check(r).values())
    json.dumps([r, check(r)], allow_nan=False)


def test_invalid_dimensions():
    with pytest.raises(AssertionError):
        witness(8, 8, 31)


def test_before_filter():
    from src.coverage import split_totals

    r = split_totals(count([512, 513], 512), dict(native_bars=1525, short_runs=3), 512)
    assert (
        r["omitted_bars"] == 500
        and r["full"] == 3
        and r["starts_kept_in_cache"] == 1022
    )
    with pytest.raises(AssertionError):
        split_totals(count([512, 513], 512), dict(native_bars=1537, short_runs=1), 512)
