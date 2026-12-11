"""Encode one qualified native-period OHLC sequence, and read it without historical tokens."""

import numpy as np
import torch

from .common import release
from .budget import training_steps
from .prices import price_inputs, quotes
from .model import Learner


@torch.no_grad()
def encode_windows(net, rows, periods, device):
    return encode_prices(net, rows["value"][..., :4], rows["time"], periods, device)


@torch.no_grad()
def encode_prices(net, ohlc, minute_starts, periods, device):
    price, time = np.asarray(ohlc), np.asarray(minute_starts)
    periods = np.asarray(periods)
    if (
        price.ndim != 3
        or price.shape[1:] != (512, 4)
        or time.shape != price.shape[:2]
        or periods.shape != (len(price),)
    ):
        raise ValueError(
            "Expected OHLC [batch,512,4], local minute indices [batch,512], one native period per window"
        )
    if (
        not np.issubdtype(time.dtype, np.integer)
        or not np.isin(periods, (1, 5, 15)).all()
        or (np.diff(time, axis=1) < periods[:, None]).any()
    ):
        raise ValueError("Invalid native period or overlapping/unsorted bar addresses")
    o, h, low, c = np.moveaxis(price, -1, 0)
    if (
        not np.isfinite(price).all()
        or (low <= 0).any()
        or (low > np.minimum(o, c)).any()
        or (h < np.maximum(o, c)).any()
    ):
        raise ValueError("Invalid price geometry")
    x = torch.as_tensor(price_inputs(price, time, periods), device=device)
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        return net.encoder(x)


@torch.no_grad()
def decode_quotes(net, state, first_open):
    with torch.autocast(
        device_type=state.device.type, dtype=torch.bfloat16, enabled=state.is_cuda
    ):
        fields = net.decode(state)
    return quotes(
        fields, torch.as_tensor(first_open, device=state.device, dtype=torch.float64)
    )


def reconstruct(net, market, addresses, anchors, device, return_states=False):
    parts, states = [], []
    for i in range(0, len(addresses), 2):
        group = addresses[i : i + 2]
        rows = np.stack([market.get(a, 512) for a in group])
        state = encode_windows(net, rows, [market.runs[a[0]][2] for a in group], device)
        parts.append(decode_quotes(net, state, anchors[i : i + 2]).cpu().numpy())
        if return_states:
            states.append(state.float().cpu().numpy())
    return (
        (np.concatenate(parts), np.concatenate(states))
        if return_states
        else np.concatenate(parts)
    )


def load_checkpoint(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["identity"]["release"] != release() or ck["step"] != training_steps(
        ck["identity"]
    ):
        raise ValueError("Expected the full-budget checkpoint for this sealed decoder")
    net = (
        Learner(arm=ck["identity"]["arm"], loss_weights=ck["identity"]["loss_weights"])
        .to(device)
        .eval()
    )
    net.load_state_dict(ck["model"])
    return net.requires_grad_(False)
