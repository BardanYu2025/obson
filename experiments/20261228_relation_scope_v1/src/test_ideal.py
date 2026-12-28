import numpy as np
from coverage import seen, blocks, collide, boards
from ideal import walk, exact, probe, label
import torch


def test_grid():
    for n in (96, 192, 384):
        keep = seen(n, [64, 128, 512])
        all_pairs = np.zeros((512, 512), bool)
        for u in [64, 128, 512]:
            all_pairs[512 - u : 512 - u // 2, 512 - u // 2 :] = True
        addr = blocks(n)
        for i in range(8):
            for j in range(8):
                assert (
                    abs(keep[i, j] - all_pairs[addr == i][:, addr == j + 8].mean())
                    < 1e-12
                )
        assert np.all(seen(n, [n]) == 1)


def test_switch():
    for n in [96, 192, 384]:
        z = collide(n)
        assert z["answers"][0] == [[1, 0], [0, 1]]
        assert z["old_max_error"] < 1e-9
        assert z["aligned_interaction"] > 0


def test_complete():
    q = walk(256, 722).numpy()
    batch = np.tile(q, (1, 16, 1))
    n = 96
    c = seen(n, [n])
    v = boards(batch, n, c)
    assert (
        np.all(v[:, 0] == v[:, 1])
        and np.all(v[:, 0] == v[:, 2])
        and np.all(v[:, 3] == 0)
    )


def test_probe():
    x = walk(256, 977)
    a = exact(x)
    assert sum(t.shape[1] for t in a.values()) == 224
    raw = torch.from_numpy(a["raw"])
    z = label(x)
    result = probe(raw, raw, z, z)
    assert result["parents"] > 0 and 0 <= result["board_all"] <= 1
