"""Check every address, no neural activity. Independent per-row role rotations."""

import hashlib
import json

import numpy as np
from checks import ROOT, seal


def draw(seed, new):
    rng = np.random.default_rng(seed + 70000)
    grid = rng.permutation(24012).reshape(4002, 6)
    home = np.empty(grid.size, int)
    home[grid] = np.arange(6)
    epochs = []
    for e in range(24):
        if e % 6 == 0 and new:
            # Randomise the six epochs separately for each row, so that the
            # candidate role is no longer tied to another physical column.
            shift = np.argsort(rng.random(grid.shape), axis=1)
        if new:
            perm = (np.arange(6)[None, :] + shift[:, [e % 6]]) % 6
            which = np.take_along_axis(grid, perm, axis=1)
        else:
            which = grid[:, (np.arange(6) + e) % 6]
        use = np.delete(which, [2 * e, 2 * e + 1], axis=0)
        epochs.append(np.stack([rng.permutation(use[:, k]) for k in range(6)]))
    x = np.stack(epochs).reshape(24, 3, 2, 125, 32)
    assert all(len(np.unique(z)) == 24000 for z in x)
    counts = np.bincount(x.ravel(), minlength=24012)
    assert set(counts) == {23, 24}
    for j in range(3):
        for r in range(2):
            assert set(np.bincount(x[:, j, r].ravel(), minlength=24012)) == {3, 4}
    return x.transpose(0, 3, 1, 2, 4).reshape(3000, 3, 2, 32).copy(), home


def examine(seed, new):
    x, home = draw(seed, new)
    pairs = (x[:, :, 0, :, None].astype("i4") * len(home) + x[:, :, 1, None, :]).ravel()
    u = np.unique(pairs)
    a, b = divmod(u, len(home))
    counts = np.bincount(a, minlength=len(home))
    sources = np.bincount(a * 6 + home[b], minlength=6 * len(home)).reshape(-1, 6)
    if not new:
        assert (home[b] == (home[a] + 1) % 6).all()
    return dict(
        order=hashlib.sha256(x.tobytes()).hexdigest(),
        distinct=len(u),
        avg=counts.mean(),
        columns=np.bincount((sources > 0).sum(1), minlength=7).tolist(),
    )


if __name__ == "__main__":
    data = {"release": seal()}
    for seed in (873, 874):
        data[seed] = {m: examine(seed, m == "new") for m in ["old", "new"]}
    with (ROOT / "runs/rotation.json").open("x") as f:
        json.dump(data, f, indent=2)
