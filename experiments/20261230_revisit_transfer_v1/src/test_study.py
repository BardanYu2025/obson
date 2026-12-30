from itertools import combinations
from copy import deepcopy
import numpy as np
import pytest

import study as s
import desk


def test_pair_formula_and_nullspace():
    a, b, c, d = np.random.default_rng(9).integers(-15, 16, size=(4, 1000))
    overlap = np.maximum(
        0,
        np.minimum(np.maximum(a, b), np.maximum(c, d))
        - np.maximum(np.minimum(a, b), np.minimum(c, d)),
    )
    np.testing.assert_array_equal(
        abs(a - d) + abs(b - c) - abs(a - c) - abs(b - d),
        2 * np.sign((a - b) * (c - d)) * overlap,
    )
    assert not s.teacher(np.arange(256)[None]).any()
    q = np.random.default_rng(19).integers(0, 250, (18, 256))
    np.testing.assert_allclose(s.teacher(q), s.teacher(3000 - 3 * q), atol=1e-12)
    np.testing.assert_allclose(s.shifted(s.shifted(s.teacher(q))), s.teacher(q))


def test_distinct_views():
    x = np.random.default_rng(2).integers(0, 20, (6, 512, 4))
    u = s.observations(x)
    x[:, 257::2] += 68
    v = s.observations(x)
    np.testing.assert_array_equal(u["teacher"], v["teacher"])
    for k in s.NAMES:
        assert not np.allclose(u[k], v[k])
    assert not v["enter"].any()
    x[:, ::2] = 0
    w = s.observations(x)
    for k in s.NAMES:
        np.testing.assert_array_equal(w[k], v[k])


def test_entry_distinct_from_stay():
    base = np.repeat(np.arange(8) * 100, 16)
    b = np.tile([0, 0, 100, 100], 32)
    a = np.stack([np.r_[base, b], np.r_[base, b]])
    a[:, 128 + 16 :] = 200
    a[1, 128:144] = np.tile([0, 100], 8)
    a[:, 160:176] = np.tile([300, 400], 8)
    stay, enter = s.exam(a)
    np.testing.assert_array_equal(stay[0], stay[1])
    assert not np.allclose(enter[0], enter[1])


def test_order_and_single_scalar():
    rng = np.random.default_rng(20103)
    x = rng.normal(size=(90, 3, 2, 1))
    assert (s.score(x).prod(1) == 1).all()
    z = rng.normal(size=(90, 3, 2, 4))
    y = s.score(z)
    z[:, 0] = z[:, 0, ::-1]
    np.testing.assert_array_equal(s.score(z), y * np.array([-1, -1, 1]))
    assert (y.prod(1) < 0).any()


def test_calendar_and_separation():
    rows = [
        (
            str(j),
            str(j),
            512 * (j + 3 * k + 6 * i),
            s.BLOCK * i + 4096 * j + 512 * k,
            s.BLOCK * i + 4096 * j + 512 * k + 511,
        )
        for i in range(70)
        for j in range(3)
        for k in range(2)
    ]
    groups = s.assign(rows, 13)
    assert len(groups) == 70 and groups == s.assign(rows, 13)
    for g in groups:
        for a, b in combinations(g, 2):
            assert a[0][0] != b[0][0] and s.disjoint(sorted(a), sorted(b))
    main, private = s.split(groups)
    assert (
        len(main) == 10
        and len(private) == 60
        and len(set(sum([x for g in main + private for x in g], []))) == 420
    )


def test_flat_and_controls():
    x = np.full((6, 512, 4), 9)
    assert not s.quiet(x).any()
    assert all(np.isfinite(v).all() and not v.any() for v in s.observations(x).values())
    x[:, 1::2, 3] = 7
    x[:, :, -2] = 7
    x[:, -1, 3] = 9
    assert s.quiet(x).all()


def test_answers_and_blinding():
    rows = np.arange(360).reshape(60, 6).tolist()
    y = np.tile([-1, 1, 1], (60, 1))
    answers = []
    for role in desk.ROLES:
        public, key = desk.deck(rows, role)
        record = dict(id="fake", role=role, answers=[])
        for j, (g, e, sign, order, dup) in enumerate(key):
            assert public[j] == [g * 6 + slot for slot in order]
            assert (-1) ** ((order[0] + order[2]) % 2) == sign
            if dup:
                assert j - next(i for i, v in enumerate(key) if v[:2] == [g, e]) >= 36
            record["answers"].append(
                dict(
                    pick="direct" if y[g, e] * sign == 1 else "cross",
                    marks=[[a, 256 + a] for a in order],
                )
            )
        spec = dict(id="fake", items=key)
        answers.append(desk.decode(record, role, spec))
        wrong = deepcopy(record)
        wrong["answers"][0]["marks"][0] = [None, 400]
        with pytest.raises(ValueError):
            desk.decode(wrong, role, spec)
        with pytest.raises(ValueError):
            desk.decode(record, "wrong", spec)
    ys, ms, rs = zip(*answers)
    assert all(np.array_equal(v, y) for v in ys)
    ctr = {k: -y for k in s.SIMPLE}
    res = desk.assess(
        np.stack(ys), np.stack(ms), rs, dict(ctr, teacher=y), np.arange(60)
    )
    assert res["teacher_supported"] and res["negative"] == 60
    assert not desk.assess(
        np.stack(ys), np.stack(ms), rs, dict(ctr, teacher=-y), np.arange(60)
    )["teacher_supported"]
