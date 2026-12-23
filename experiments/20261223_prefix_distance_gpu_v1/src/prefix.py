"""All 512 independent cuts. Source row first, truth only after a hard read."""

import numpy as np
import torch

from .identity import atomic
from .inference import read


def summarize(q, p, lengths, tick):
    b, n = q.shape[:2]
    right = lengths == n
    live = np.isfinite(p).all(2)
    if p.shape != q.shape or not np.array_equal(
        live, np.arange(n)[None, :] >= n - lengths[:, None]
    ):
        raise ValueError("wrong prefix or missing position")
    field = (np.abs(np.log(p / q)) * 10000 < 0.5) & right[:, None, None]
    hit = field.all(2)
    full = hit.all(1)
    grid = tick > 0
    tick_ok = (np.abs(p - q).max(2) < 0.5 * tick[:, None]) & right[:, None]
    counts = dict(
        length_hits=int(right.sum()),
        length_short=int((lengths < n).sum()),
        length_mae=float(np.abs(lengths - n).mean()),
        complete=int(full.sum()),
        bar_hits=int(hit.sum()),
        bars=int(b * n),
        self_hits=int(hit[:, -1].sum()),
        first_hits=int(hit[:, 0].sum()),
        half_tick_complete=int(tick_ok[grid].all(1).sum()),
    )
    return counts, field, hit, full


@torch.no_grad()
def every_prefix(net, q, tick, unit, device, folder, states, prices):
    # No padding across closing times and no future passed even to the encoder.
    b, N = q.shape[:2]
    if N != net.n or not 0 < b < 65536:
        raise ValueError("unexpected panel")
    # Index [closing time - 1, requested bar - 1]. Upper triangle is outside the query.
    table = np.zeros((N, N, 5), dtype=np.uint16)
    lengths = np.zeros((b, N), dtype=np.uint16)
    perfect = np.zeros((b, N), dtype=bool)
    rows = []
    old_hits = np.zeros(b, dtype=np.int64)
    old_total = 0
    solo_states = []
    solo_prices = []
    solo_lengths = []
    solo_different = 0
    solo_max_bp = 0.0
    for n in range(1, N + 1):
        part = q[:, :n]
        z = states(net, part, unit, device)
        p, k = prices(net, z, n, unit, device)
        counts, field, hit, full = summarize(part, p, k, tick)
        table[n - 1, :n, :4] = field.sum(0)
        table[n - 1, :n, 4] = hit.sum(0)
        count = max(0, n - (N - N // 8))
        old_hits += hit[:, :count].sum(axis=1)
        old_total += count
        perfect[:, n - 1] = full
        lengths[:, n - 1] = k
        # A fixed second check: only the first mother's vector, by itself, always the same shape.
        # Unlike aggregate pricing, the returned tensor here is never cropped before storage.
        y, num = read(net, torch.tensor(z[:1], device=device), unit)
        y = y[0].cpu().numpy()
        length = int(num.item())
        h = min(n, length, int(k[0]))
        err = 1e4 * np.abs(np.log(y[:h] / p[0, -h:][::-1])).max()
        solo_max_bp = max(solo_max_bp, float(err))
        solo_different += int(length != k[0])
        solo_states.append(z[0].copy())
        solo_prices.append(y)
        solo_lengths.append(length)
        rows.append(counts)
        if n % 128 == 0:
            print(f"Independent prefix reads {n}/{N}", flush=True)
    total = b * N * (N + 1) // 2
    hits = int(table[..., 4].sum())
    if total != sum(v["bars"] for v in rows) or hits != sum(
        v["bar_hits"] for v in rows
    ):
        raise ArithmeticError("triangle coverage")
    if folder is not None:
        with atomic(folder / "all-prefixes.npz") as tmp:
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    counts=table,
                    fields=["open", "high", "low", "close", "joint"],
                    lengths=lengths,
                    complete=perfect,
                )
        with atomic(folder / "isolated.npz") as tmp:
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    z=np.stack(solo_states),
                    price=np.stack(solo_prices),
                    length=solo_lengths,
                )
    return dict(
        windows=b,
        closes=N,
        bar_questions=total,
        bar_hits=hits,
        exact_length_total=int((lengths == np.arange(1, N + 1)).sum()),
        prefixes=b * N,
        complete_prefixes=int(perfect.sum()),
        complete_windows=int(perfect.all(1).sum()),
        oldest_by_window=old_hits.tolist(),
        oldest_questions_per_window=old_total,
        complete_final=int(perfect[:, -1].sum()),
        grid_windows=int((tick > 0).sum()),
        worst_length_hit_rate=float((lengths == np.arange(1, N + 1)).mean(0).min()),
        by_length_oldest_first=rows,
        isolated_length_disagreements=solo_different,
        isolated_max_common_difference_bp=solo_max_bp,
        all_bars_of_all_prefixes=hits == total,
    )


@torch.no_grad()
def verify_isolated(net, unit, device, path):
    # No original quotes, timestamps, other rows or true lengths in the decoding call.
    with np.load(path, allow_pickle=False) as data:
        z = data["z"]
        p = data["price"]
        k = data["length"]
    if z.dtype != np.float32 or z.shape != (net.n, net.decoder.project.in_features):
        raise ValueError("Incomplete isolated panel")
    if p.shape != (net.n, net.n, 4) or k.shape != (net.n,):
        raise ValueError("Replay shape")
    for i in range(net.n):
        y, num = read(net, torch.tensor(z[i : i + 1], device=device), unit)
        if num.item() != k[i]:
            raise ValueError("length mismatch")
        torch.testing.assert_close(
            y[0].cpu(), torch.from_numpy(p[i]), equal_nan=True, rtol=1e-7, atol=1e-7
        )
