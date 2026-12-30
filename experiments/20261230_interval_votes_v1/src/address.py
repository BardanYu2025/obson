"""Read archived integer OHLC values. No labels or neighboring bars."""

import numpy as np


def quotes(tape, ids):
    return tape[ids[:, None] + np.arange(512), 1:]
