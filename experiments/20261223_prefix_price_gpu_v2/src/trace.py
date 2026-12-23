"""Track the SAME high/low across later closes. No oracle length enters read()."""

import numpy as np
import torch

from .identity import atomic
from .inference import read
from .net import factors


def bytes32(z):
    """Cut the computation graph, transmit only the actual contiguous FP32 bytes."""
    if z.dtype != torch.float32:
        raise ValueError("Wrong snapshot precision")
    v = z.detach().contiguous().cpu().numpy()
    return np.frombuffer(v.tobytes(), dtype=np.float32).reshape(v.shape).copy()


@torch.no_grad()
def trace(net, q, tick, rows, unit, device, folder):
    # First eligible member of each block in a hash-ordered panel. One for the timing trial.
    chosen = {}
    for r, row in enumerate(rows):
        if tick[r] > 0:
            chosen.setdefault(row[3], r)
    ids = list(chosen.values())
    if folder is None:
        ids = ids[:1]
    n = net.n
    tasks = [(i, f) for i in (0, 1, 94) if i < n for f in (1, 2)]
    cols = [
        "base_length",
        "changed_length",
        "equal_input",
        "equal_state",
        "direction_l2",
        "signed_ticks",
        "spill_ticks",
        "base_error_bp",
        "base_joint",
        "pass",
    ]
    result = np.full((len(ids), len(tasks), n, len(cols)), np.nan)
    prices = np.full((len(ids), n, 4), np.nan)
    for sample, idx in enumerate(ids):
        batch = np.repeat(q[idx : idx + 1], len(tasks) + 1, axis=0)
        clean, _, clean_a = factors(torch.tensor(batch.copy(), device=device), unit)
        for j, (i, f) in enumerate(tasks, 1):
            batch[j, i, f] += tick[idx] if f == 1 else -tick[idx]
        if batch.min() <= 0:
            raise ValueError("One-tick price not feasible")
        x, _, a = factors(torch.tensor(batch, device=device), unit)
        eq = [bool((clean[j, i] == x[j, i]).all()) for j, (i, f) in enumerate(tasks, 1)]
        for lo in range(0, n, 8):
            stop = min(lo + 8, n)
            # Compare the SAME batch slot twice, including before the changed bar.
            baseline = bytes32(net.encoder(clean[:, :stop], clean_a, lo))
            z = bytes32(net.encoder(x[:, :stop], a, lo))
            # One close per batch, variations aligned. True position used only afterwards.
            for k in range(lo, stop):
                b = baseline[:, k - lo]
                u = z[:, k - lo]
                if not np.array_equal(b[0], u[0]):
                    raise ValueError("Unchanged control slot changed")
                previous, original_lengths = read(
                    net, torch.tensor(b, device=device), unit
                )
                original = previous[:, : k + 1].cpu().numpy()
                before = original_lengths.cpu().numpy()
                y, lengths_tensor = read(net, torch.tensor(u, device=device), unit)
                y = y[:, : k + 1].cpu().numpy()
                lengths = lengths_tensor.cpu().numpy()
                prices[sample, k] = y[0, 0]
                for j, (i, f) in enumerate(tasks, 1):
                    if k < i:
                        if not np.array_equal(b[j], u[j]):
                            raise ValueError("Later wick changed earlier state")
                        continue
                    age = k - i
                    good = before[j] == lengths[j] == k + 1
                    delta = y[j] - original[j]
                    signed = delta[age, f] / (tick[idx] if f == 1 else -tick[idx])
                    delta[age, f] = 0.0
                    spill = np.abs(delta).max() / tick[idx]
                    base_error = (
                        np.max(np.abs(np.log(original[j, age] / q[idx, i]))) * 1e4
                    )
                    d = np.linalg.norm(u[j].astype("f8") - b[j]) / np.linalg.norm(
                        b[j].astype("f8")
                    )
                    result[sample, j - 1, k] = [
                        before[j],
                        lengths[j],
                        eq[j - 1],
                        np.array_equal(b[j], u[j]),
                        d,
                        signed,
                        spill,
                        base_error,
                        before[j] == k + 1 and base_error < 0.5,
                        good and 0.5 <= signed <= 1.5 and spill < 0.5,
                    ]
    if folder is not None:
        with atomic(folder / "trace.npz") as tmp:
            with tmp.open("wb") as file:
                np.savez_compressed(
                    file,
                    windows=ids,
                    tasks=tasks,
                    columns=cols,
                    values=result,
                    tick=tick[ids],
                    q=q[ids],
                    own_close_ohlc=prices,
                )
    return {
        "windows": ids,
        "columns": cols,
        "positions_fields_zero_based": tasks,
        "by_bar": {
            f"{i + 1}-{'upper' if f == 1 else 'lower'}": {
                "closes": list(range(i + 1, n + 1)),
                "pass": result[:, j, i:, 9].mean(0).tolist() if ids else [],
                "base_joint": result[:, j, i:, 8].mean(0).tolist() if ids else [],
                "equal_input": int(result[:, j, i, 2].sum()),
                "equal_state": result[:, j, i:, 3].sum(0).tolist(),
            }
            for j, (i, f) in enumerate(tasks)
        },
    }
