from src.market import timeline, questions
import numpy as np


def test_minimum():
    for n in (512, 513, 1025, 1026):
        a = np.zeros(n * 2, dtype=[("time", "i4")])
        a["time"] = np.tile(np.arange(n), 2)
        runs = [
            ("al", "a", 1, "development", 0, n),
            ("al", "b", 1, "development", n, n),
        ]
        assert len(timeline(runs, a, "development")) == n // 513
        assert len(timeline(runs, a, "train")) == 0


def test_separation():
    r = [("p", "a", "b", 0, 0, k * 30000, k * 30000 + 512, k // 2) for k in range(40)]
    for i, *cand in questions(r):
        assert len({r[j][-1] for j in cand}) == 6
        assert all(r[i][5] > r[j][6] + 28 * 1440 for j in cand)
