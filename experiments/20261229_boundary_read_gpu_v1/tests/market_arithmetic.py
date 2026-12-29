"""Read-only replication from prices and old counts. Never load a neural weight."""

import sys
from pathlib import Path

import numpy as np
from src import data
from src import questions as q
from src.evaluate import old_rows, subsets
from src.identity import ROOT, SOURCE, check, read, sha
from src.questions import measure, paired
from src.verify import ORDER

for file, s in read(ROOT / "configs/tape.json")["files"].items():
    check(Path(sys.argv[1]) / file, s)
assert sha(sys.argv[2]) == SOURCE["table_sha"]
panel = data.Panel(Path(sys.argv[1]), read(sys.argv[2]))
assert panel.spec == read(ROOT / "configs/windows.json")["addresses"]
assert q.support(panel.get("dev")) == read(ROOT / "configs/windows.json")["coverage"]
assert data.reader_panels(panel.get("read"))[1] == read(
    ROOT / "configs/read_panels.json"
)
for k in ["read", "dev"]:
    w = panel.get(k)
    y, h = q.questions(w)
    b = q.Boards(y)
    rows = b.stats(y)
    assert q.summary(rows)["four"] == 1
    for i in range(3):
        np.testing.assert_allclose(rows[:, i, 4:8], q.board_counts(y[:, i], y[:, i]))
    print(
        k,
        len(y),
        len(b.idx),
        q.summary(rows, True),
        "grid",
        sum(w.tick > 0),
        "gap",
        sum(w.end - w.start > 511),
        flush=True,
    )
for arm in ["873-A", "874-A"]:
    path = Path(sys.argv[3]) / "formal" / arm / "long"
    check(path / "mothers.npz", ORDER["arms"][arm]["mothers"])
    field = read(path / "relations.json")
    for nm in ["trained", "original", "raw", "raw_trained", "fixed", "shuffled"]:
        prev = old_rows(path / "mothers.npz", nm, w)
        np.testing.assert_array_equal(prev[:, :, [4, 5, 8]], rows[:, :, [0, 1, 4]])
        for key, m in [("held", w.held), ("seen", ~w.held)]:
            old = prev[m, :, 4:12]
            stats = np.pad(old, ((0, 0), (0, 0), (0, 2)))
            expected = [field[nm][key][k] for k in q.NAMES[:4]]
            np.testing.assert_allclose(
                measure(stats.sum(0)).mean(0)[:4], expected, rtol=0, atol=1e-14
            )
            assert all(
                paired(stats, stats, g[m])["supported"] for g in [w.product, w.blocks]
            )
    print(
        arm,
        "all 6 references agree with review, including eligibility, counts, aggregates, bootstrap support",
    )
print({k: int(m.sum()) for k, m in subsets(panel, w, y).items()})
