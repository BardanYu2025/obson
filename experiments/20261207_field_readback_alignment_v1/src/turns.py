"""Physical turn definition from the parent single-period evaluation."""

import numpy as np


def directions(close, deadband_log_bp):
    c = np.asarray(close, dtype=np.float64)
    # Compare prices directly. At zero the bounds are the original previous close.
    previous, current = c[:-1], c[1:]
    band = deadband_log_bp * 1e-4
    return (current > previous * np.exp(band)).astype(np.int8) - (
        current < previous * np.exp(-band)
    ).astype(np.int8)


def turn_profile(c, deadband_log_bp):
    diff = directions(c, deadband_log_bp)
    valid = np.ones(len(c), dtype=bool)
    valid[[0, -1]] = False
    peak = np.r_[False, (diff[:-1] > 0) & (diff[1:] < 0), False]
    valley = np.r_[False, (diff[:-1] < 0) & (diff[1:] > 0), False]
    flat = np.r_[False, (diff[:-1] == 0) | (diff[1:] == 0), False]
    return peak, valley, valid, flat
