import numpy as np
from artificial import walk
from forward import errors, labels, weights
from order import answer, arms, crossed, fact, fields, grade, visit
from pairs import prompts
from rotation import draw


def test_tie():
    x = np.array([[3, 1, 1, 2, 2, 1]])
    j = visit(x)
    assert np.allclose(j[0, :3], 8 / 3 - 2.5)
    assert np.allclose(j, -visit(x[:, ::-1]))


def test_odd():
    x = walk(120, 145)
    q = prompts(x, 24, True)
    for k in ["old", "level", "nested"]:
        a = fields(q.flatten(0, 1).numpy().astype(float), 24)[0][k].reshape(
            120, 4, 2, -1
        )
        np.testing.assert_allclose(a[:, 0, 0], -a[:, 2, 0], atol=1e-12)
        np.testing.assert_allclose(a[:, 0, 1], -a[:, 1, 1], atol=1e-12)
        np.testing.assert_allclose(a[:, 0], -a[:, 3], atol=1e-12)


def test_cross():
    q = walk(2048, 74).numpy().astype(float)
    f, code = arms(q, 12)
    y = fact(q, 12)
    ids = crossed(code, y, 32)
    assert len(ids) > 0
    d = grade(f, y, ids)
    assert d["scores"]["ramp"]["single"] == 0.5 and d["scores"]["quarter"]["both"] == 0
    f["records"] = {"proof": (y[:, None], y[:, None])}
    assert grade(f, y, ids)["scores"]["proof"]["both"] == 1
    assert grade(f, y, ids[:, [1, 0, 3, 2]])["scores"]["proof"]["both"] == 1
    for name, t in answer(f, ids).items():
        np.testing.assert_allclose(t, -answer(f, ids[:, [0, 1, 3, 2]])[name])


def test_outcomes_and_exclusions():
    tape = np.ones((520, 5), dtype="i8")
    tape[:, 0] = np.arange(520)
    tape[:, 4] = 100
    tape[513, 4] = 104
    stop = np.array([520])

    def get(h, end=stop, limit=600):
        return labels(tape, np.array([0]), end, h, limit)

    assert get(1)[1][0, 1] == 1
    assert get(5)[1][0, 4] > 0
    assert not len(get(1, np.array([512]))[0])
    assert not len(get(1, limit=512)[0])
    tape[514:, 0] += 1
    assert not len(get(5)[0]) and len(get(1)[0])
    assert np.max(errors(get(1)[1], get(1)[1])) == 0


def test_neighbour_tie():
    v = np.zeros((2, 100))
    v[1, :30] = 1
    w = weights(v)
    assert np.allclose(w[0], 0.01) and np.allclose(w[1, 30:], 2 / 70 / 32)


def test_rotate():
    x, cols = draw(873, True)
    assert x.shape == (3000, 3, 2, 32)
    assert (cols[x[0, 0, 0]] == cols[x[0, 0, 1]]).any()
