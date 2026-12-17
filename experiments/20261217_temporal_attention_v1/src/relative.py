"""One closed, qualified window per row. Price scale stays outside the network."""

import numpy as np

BP = 10000.0


def relative(ohlc):
    """[B,N,OHLC] -> [B,N,4] (gap, body, upper, lower) in log bp, no clipping."""
    p = np.asarray(ohlc, dtype=np.float64)
    if p.ndim != 3 or p.shape[-1] != 4 or not len(p) or not 1 <= p.shape[1] <= 512:
        raise ValueError("expected nonempty [batch, 1..512, 4]")
    if not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("price")
    o, h, lo, c = p.transpose(2, 0, 1)
    top, bottom = np.maximum(o, c), np.minimum(o, c)
    if (h < top).any() or (lo > bottom).any():
        raise ValueError("OHLC envelope")
    # No dependency on the bar before the start of the window.
    last = np.concatenate([o[:, :1], c[:, :-1]], 1)
    fields = [(o, last), (c, o), (h, top), (bottom, lo)]
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        return BP * np.stack([np.log1p((a - b) / b) for a, b in fields], -1)


def restore(fields, first_open):
    """Inverse for the input audit only. No model or model output is required."""
    x = np.asarray(fields, dtype=np.float64)
    anchor = np.asarray(first_open, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 4 or not len(x) or not 1 <= x.shape[1] <= 512:
        raise ValueError("field shape")
    if (
        anchor.shape != (len(x),)
        or (anchor <= 0).any()
        or not np.isfinite(anchor).all()
    ):
        raise ValueError("first open")
    if not np.isfinite(x).all() or x[:, 0, 0].any() or (x[..., 2:] < 0).any():
        raise ValueError("invalid relative prices")
    g, body, u, d = x.transpose(2, 0, 1) / BP
    c = (g + body).cumsum(1)
    o = c - body
    h = np.maximum(o, c) + u
    lo = np.minimum(o, c) - d
    with np.errstate(over="raise", under="raise", invalid="raise"):
        return anchor[:, None, None] * np.exp(np.stack([o, h, lo, c], -1))
