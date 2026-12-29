"""One forward per natural record and checkpoint. Discard each hidden bank after scoring."""

import io
import numpy as np
import torch

from .engine import scored_records, price_metrics
from .geometry import raw_scores, BASES
from .identity import CFG
from .runtime import clock
from .inference import batch, decode, device, encode_batch
from .scoring import section
from .storage import materialize, arrays


@torch.no_grad()
def capture(net, q):
    seen = []
    hook = net.encoder[-1].register_forward_hook(lambda mod, args, h: seen.append(h))
    try:
        record = encode_batch(net, q)
    finally:
        hook.remove()
    if len(seen) != 1 or seen[0].shape != (len(q), 512, 512):
        raise ValueError("hidden hook")
    # Both comparisons see exactly the state from the same computation.
    return record, seen[0].flatten(1)


def cosine(a, b, ix):
    # FP64 reductions. Zero vectors tie. No prototype, centering, or normalization across rows.
    ix = torch.as_tensor(ix, device=a.device, dtype=torch.long)
    x = a.double()[:, None, :]
    y = b.index_select(0, ix.flatten()).reshape(len(a), 8, -1).double()
    denom = torch.linalg.vector_norm(x, dim=2) * torch.linalg.vector_norm(y, dim=2)
    out = ((x * y).sum(2) / denom.masked_fill(denom == 0, 1)).cpu().numpy()
    if not np.isfinite(out).all() or abs(out).max() > 1 + 1e-10:
        raise FloatingPointError("cosine")
    return out


@torch.no_grad()
def paired(net, prices, w, ids, timing):
    dev = device(net)
    if timing is not None:
        start = clock(dev)
    # Only one hidden gallery for the current block and current network.
    h = torch.empty((len(prices), 512 * 512), device=dev, dtype=torch.float32)
    c = torch.empty((len(prices), 4093), device=dev, dtype=torch.float32)
    for s in batch(len(prices)):
        z, t = capture(net, prices[s])
        h[s].copy_(t)
        c[s].copy_(torch.from_numpy(z[:, 3:]))
    if timing is not None:
        timing["gallery"] += clock(dev) - start
    hscore = []
    cscore = []
    records = []
    for s in batch(len(w)):
        z, t = capture(net, w.price[s])
        hscore.append(cosine(t, h, ids[s]))
        cscore.append(cosine(torch.from_numpy(z[:, 3:]).to(dev), c, ids[s]))
        records.append(z)
    return np.concatenate(records), np.concatenate(cscore), np.concatenate(hscore)


def segment(net, zero, prices, w, ids, refs, dims, timing=None):
    if timing is not None:
        timing["gallery"] = 0.0
        start = clock(device(net))
    assert ids.shape == (len(w), 8) and ids.min() >= 0 and ids.max() < len(prices)
    out = {}
    a, out["sim_trained"], out["sim_hidden"] = paired(net, prices, w, ids, timing)
    b, out["sim_initial"], out["sim_hidden_initial"] = paired(
        zero, prices, w, ids, timing
    )
    # Keep old direction scores separate, reusing exactly the same records.
    out.update(scored_records(a, b, w.price, w.product, refs, dims))
    y = np.concatenate([decode(net, a[s]) for s in batch(len(w))])
    for k, (n, side) in dims.items():
        u, v = section(y, n, side)
        out[k + "_decoded"] = v.max(1) - u.max(1)
    for k, v in price_metrics(w.price, y, w.tick).items():
        out["price_" + k] = v
    if timing is not None:
        timing["query"] = clock(device(net)) - start - timing["gallery"]
    return out


def compact(ids, ix):
    old, back = np.unique(ids[ix], return_inverse=True)
    local = back.reshape(-1, 8)
    assert np.array_equal(old[local], ids[ix])
    return old, local


def controls(early, w, ids, group):
    buf = {name: np.full((len(w), 8), np.nan) for name in BASES}
    for k in np.unique(group):
        i = np.flatnonzero(group == k)
        old, local = compact(ids, i)
        for name, x in raw_scores(early.price[old], w.price[i], local).items():
            buf[name][i] = x
    if not all(np.isfinite(v).all() for v in buf.values()):
        raise ValueError("price controls")
    return dict(**buf, ids=ids, group=group)


def collect(folder, plan, net, zero, refs, early, w, ids, group, cells):
    dims = {k: (p.span, p.side) for k, (p, _) in cells.items()}
    rows = []
    for k in np.unique(group):
        ix = np.flatnonzero(group == k)
        old, local = compact(ids, ix)
        print(
            f"{folder.name} block {k + 1}/{group.max() + 1} gallery {len(old)} queries {len(ix)}",
            flush=True,
        )
        path = folder / f"scores-{k:05d}.npz"

        def run():
            s = segment(net, zero, early.price[old], w.take(ix), local, refs, dims)
            return dict(row=ix, **s)

        materialize(path, plan, run)
        block = arrays(path)
        assert np.array_equal(block["row"], ix)
        rows.append(block)
    order = np.concatenate([r["row"] for r in rows]).argsort()
    result = {k: np.concatenate([r[k] for r in rows])[order] for k in rows[0]}
    assert np.array_equal(result["row"], np.arange(len(w)))
    return result


def verify_price(panel, w, scores, data):
    # Original 1-minute development archive. No use in scoring or initialization.
    with np.load(io.BytesIO(data), allow_pickle=False) as original:
        for k, t in (
            ("ids", [r[2] for r in panel.rows["dev"]]),
            ("blocks", w.blocks),
            ("ticks", w.tick),
        ):
            np.testing.assert_array_equal(original[k], t)
        ma = np.column_stack(
            [scores["price_" + k] for k in ("mae_bp", "old_bp", "recent_bp")]
        )
        drift = np.abs(ma - original["mae"])
        changes = np.abs(
            np.column_stack([scores["price_half_bp"], scores["price_far_half_bp"]])
            - original["per"][:, 1:3]
        )
    if (
        not np.isfinite(drift).all()
        or not np.isfinite(changes).all()
        or drift.max() > CFG["drift_bp"]
        or changes.mean(0).max() > 1e-5
    ):
        raise ValueError("frozen price verification outside bounds")
    return dict(
        max_abs_window_drift_bp=drift.max(0).tolist(),
        different_counts=(changes > 0).sum(0).tolist(),
        mean_abs_coverage_drift=changes.mean(0).tolist(),
    )
