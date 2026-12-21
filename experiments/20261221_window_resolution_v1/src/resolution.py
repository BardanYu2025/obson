"""Post-screen resolution assessment on fixed training addresses. No model."""

from pathlib import Path
import json
import sys
import hashlib
import numpy as np
from .source import get, ROOT
from .blocks import bootstrap
from .grid import codes
from .transport import encode, decode, lengths, symbols


def panel(r):
    # Observations numbered 289..512 inclusive, same 224 comparisons in each pair.
    res = []
    for v in (abs(r), r):
        x = np.lib.stride_tricks.sliding_window_view(v, 32, axis=-1)
        now = v[:, :, 288:]
        for offset in (0, 256):
            hist = x[:, :, 256 - offset : 480 - offset].mean(-1)
            val = 0.5 + 0.5 * np.sign(
                (hist[:, 0] - hist[:, 1]) * (now[:, 0] - now[:, 1])
            )
            res.extend([val[:, -1], val.mean(1)])
        res.extend([res[-4] - res[-2], res[-3] - res[-1]])
    return np.stack(res, 1)


def run(dst):
    dst.mkdir(parents=True, exist_ok=False)
    a, _ = get()
    src = json.loads((ROOT / "configs/source.json").read_text())["frozen_addresses"]
    path = ROOT.parents[1] / src["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == src["sha"]
    f = np.load(path, allow_pickle=False)
    idx = f["idx"]
    assert idx.shape == (11570, 2)
    scores = []
    sizes = []
    checked = 0
    for i in range(0, len(idx), 128):
        k = idx[i : i + 128, :, None] + np.arange(520)
        p = 1e4 * np.log(a["x"][k, :4].reshape(-1, 520, 4))
        r = np.diff(p[:, 1:513, 3], axis=1, prepend=p[:, 1:2, 0])
        scores.append(panel(r.reshape(-1, 2, 512)))
        q, _ = codes(p[:, -512:])
        sizes.append(
            np.column_stack([lengths(symbols(q, u))[0] for u in (False, True)])
        )
        for row, n in zip(q[::32], sizes[-1][::32, 0]):
            blob = encode(row)
            assert len(blob) == n and np.array_equal(decode(blob), row)
            checked += 1
    y = np.vstack(scores)
    n = np.vstack(sizes)
    assert np.array_equal(y[:, ::2], f["score"])
    result = bootstrap(y, f["blocks"], lambda v: v)
    lower, upper = np.array(result["interval"])
    est = np.array(result["estimate"])
    radius = (upper - lower) / 2
    # 27 blocks is a planning scenario, not a measured development count.
    scenario = radius * np.sqrt(result["effective"] / 27)
    result.update(
        order="size then sign. each: near1 near224 far1 far224 difference1 difference224",
        scenario_27=scenario.tolist(),
        mean_bytes=n.mean(0).tolist(),
        max_bytes=n.max(0).tolist(),
        p95_bytes=np.quantile(n, 0.95, axis=0).tolist(),
        count_over=(n > 3072).sum(0).tolist(),
        checked=checked,
        stamp=src,
        good_bytes=bool(n[:, 1].mean() <= 3072),
        precision=bool(
            lower[1] > 0.5
            and lower[5] > 0
            and radius[5] <= radius[4] * 0.5
            and scenario[5] <= 0.01
        ),
        gain=float(est[5]),
    )
    np.savez_compressed(dst / "detail.npz", panel=y, sizes=n)
    (dst / "resolution.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
