"""No market observations enter a neural model or probe. Frozen training addresses."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from .source import get, ROOT
from .grid import codes, turns
from .transport import lengths, symbols
from .blocks import bootstrap


def prices(p):
    q, anchor = codes(p)
    r, g, up, down = q.transpose(2, 0, 1)
    y = np.stack([r, g, up + np.maximum(g - r, 0), down + np.maximum(r - g, 0)], -1)
    c = anchor[:, None] + r.cumsum(1)
    back = np.stack([c - r + g, c + y[:, :, 2], c - y[:, :, 3], c], -1)
    assert np.array_equal(back, np.rint(p * 100))
    # Only the 511 previous gaps can be shifted. Same transport function as prior.
    upper = symbols(y)
    upper[:, :511, 1] = 2 * (abs(g[:, :511]) + 256)
    left = turns(p[:, :, 3])
    right = turns(back[:, :, 3], 50)
    v = np.column_stack(
        [
            np.max(abs(back / 100 - p), axis=(1, 2)),
            lengths(upper)[0],
            (left != 0).sum(1),
            ((left == right) & (left != 0)).sum(1),
            (left == 0).sum(1),
            ((left == 0) & (right != 0)).sum(1),
        ]
    )
    return y, back, v


def peak(p):
    # Last 224 observations, each relative to previous 32. No future return.
    h = np.lib.stride_tricks.sliding_window_view(p[:, :, 1], 32, axis=1)[:, 256:-1].max(
        2
    )
    return np.where(p[:, 288:, 3] > h, 0, np.where(p[:, 288:, 1] > h, 1, 2))


def observe(p):
    q, back, v = prices(p)
    role = peak(p)
    assert role.shape == (len(p), 224)
    av = np.lib.stride_tricks.sliding_window_view(
        abs(np.diff(p[:, :, 3])), 32, axis=1
    ).mean(2)
    recent, earlier = av[:, 255:479], av[:, 223:447]
    move = abs(np.diff(p[:, :, 3]))[:, 287:]
    quiet = (recent < earlier) & (move > recent)
    # This statistic prefers the larger history for the larger absolute change.
    # It is evaluated ONLY on actual paired windows. One score per pair.
    r = recent.reshape(-1, 2, 224)
    u = move.reshape(-1, 2, 224)
    score = 0.5 + 0.5 * np.sign((r[:, 0] - r[:, 1]) * (u[:, 0] - u[:, 1]))
    a = (quiet & (role == 0)).reshape(-1, 2, 224)
    witness = a.any(1)
    metrics = [(role == j) for j in range(3)] + [quiet & (role == j) for j in range(3)]
    metrics += [peak(back) != role]
    x = np.stack(metrics, 2).reshape(-1, 448, 7).mean(1)
    vals = np.column_stack(
        [x, score.mean(1), witness.mean(1), ((score == 0) & witness).mean(1)]
    )
    assert np.all(q[:, 0, 1] == 0)
    return vals, v


def run(dst):
    dst.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT / "configs/source.json").read_text())["frozen_addresses"]
    f = ROOT.parents[1] / cfg["path"]
    assert hashlib.sha256(f.read_bytes()).hexdigest() == cfg["sha"]
    data = np.load(f)
    a, runs = get()
    idx = data["idx"]
    allowed = np.zeros(len(a), bool)
    for pr, c, period, split, start, size in runs:
        if split == "train" and period == 1 and size >= 520:
            assert pr not in ("IF", "OI", "SA", "sn", "lh")
            allowed[start : start + size - 519] = True
    assert allowed[idx].all()
    stats = []
    for j in range(0, len(idx), 128):
        k = idx[j : j + 128, :, None] + np.arange(520)
        assert np.all(
            np.diff(a["m"][k], axis=1)[:, 0] == data["lag"][j : j + 128, None] * 10080
        )
        vals = 1e4 * np.log(a["x"][k[:, :, :512], :4].reshape(-1, 512, 4))
        stats.append(observe(vals))
    v, z = map(np.vstack, zip(*stats))
    t = z.sum(0)
    result = bootstrap(v, data["blocks"], lambda x: x)
    result.update(
        metrics=[
            "above",
            "back",
            "inside",
            "quiet_above",
            "quiet_back",
            "quiet_inside",
            "changed",
            "size",
            "pair_has_quiet_above",
            "pair_wrong_with_quiet_above",
        ],
        max_abs=z[:, 0].max(),
        mean_upper=z[:, 1].mean(),
        max_upper=z[:, 1].max(),
        over_3072=(z[:, 1] > 3072).mean(),
        recall=t[3] / t[2],
        false_alarm=t[5] / t[4],
        turn_counts=t[2:].tolist(),
        counts=np.rint(v[:, :7].sum(0) * 448).astype(int).tolist(),
        pair_counts=np.rint(v[:, 8:].sum(0) * 224).astype(int).tolist(),
        parents_with_evidence=(v[:, 3] > 0).sum().item(),
        products=len(np.unique(data["products"])),
    )
    np.savez_compressed(dst / "audit.npz", values=v, prices=z)
    (dst / "market.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
