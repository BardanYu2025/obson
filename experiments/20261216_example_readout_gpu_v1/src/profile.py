import numpy as np


def activity(v):
    """Flatten time by cumulative activity, symmetrically across all channels."""
    rate = np.max(v, axis=2)
    age = rate.cumsum(1) - rate
    return np.concatenate(
        [
            np.einsum("bt,btf->bf", np.exp(-age / tau), v) / tau
            for tau in (0.5, 1, 2, 4)
        ],
        1,
    )


def relation_profile(local, L, aligned=False):
    """An untrained competitor gets the same address. No first-hit times or labels."""
    a = local[:, :L]
    x = local[:, L:]
    u = a[:, :, 0].max(1, keepdims=True)
    b = a[:, :, 1].min(1, keepdims=True)
    # All four field comparisons are used in both directions.
    d = np.stack([x[:, :, 0] - u, x[:, :, 2] - u, b - x[:, :, 1], b - x[:, :, 2]], -1)
    if aligned:
        return activity((d > 0).astype(float))
    # Preserve early vs late occupancy, not the first-hit answer.
    return np.concatenate(
        [(seg > 0).mean(1) for seg in np.array_split(d, 8, axis=1)], 1
    )
