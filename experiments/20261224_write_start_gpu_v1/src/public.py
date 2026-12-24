"""Apply a trained public.pt to a single closed window or a saved state."""

import torch
import numpy as np
from .model import Model
from .inference import encode_batch, decode


def load_model(path, device):
    net = Model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.to(device).eval()


def encode(net, quotes):
    q = np.asarray(quotes, dtype=np.float64)
    if (
        q.ndim != 2
        or q.shape[1] != 4
        or not 1 <= len(q) <= 512
        or not (np.isfinite(q).all() and (q > 0).all())
    ):
        raise ValueError("expected 1..512 complete OHLC rows")
    o, h, low, c = q.T
    if np.any((h < np.maximum(o, c)) | (low > np.minimum(o, c))):
        raise ValueError("invalid bar")
    return encode_batch(net, q[None])[0].tobytes()


def recover(net, record):
    if len(record) != 16384:
        raise ValueError("record size")
    return decode(net, np.frombuffer(record, dtype="<f4").copy()[None])[0]
