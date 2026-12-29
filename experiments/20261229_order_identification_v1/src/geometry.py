"""Four orientations of two disjoint subpaths, in logarithmic OHLC units."""

EVAL = (12, 24, 28)


def flip(x):
    # time reversal and price reflection. The first open and last close stay fixed.
    pivot = x[:, :1, :1] + x[:, -1:, 3:]
    return pivot - x.flip(1)[:, :, [3, 2, 1, 0]]
