"""Only strict closing turns, no encoding or transport."""

import numpy as np


def turns(c, threshold=0.5):
    d = np.diff(c, axis=-1)
    return (d[:, :-1] > threshold).astype(int) * (d[:, 1:] < -threshold) - (
        d[:, :-1] < -threshold
    ).astype(int) * (d[:, 1:] > threshold)
