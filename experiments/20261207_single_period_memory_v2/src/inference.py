"""Reusable interface for already qualified, chronological, same-contract native-period bars."""

import numpy as np
import torch

from .data import features
from .common import sha
from .model import Encoder
from .prepare import BAR
from .readout import QuoteReader, load_reader_states, quotes


def load(checkpoint, readers, device):
    # The input checkpoint is the digest-verified checkpoint from the experiment package.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = Encoder().to(device).eval()
    encoder.load_state_dict(
        {
            k.removeprefix("encoder."): v
            for k, v in state["model"].items()
            if k.startswith("encoder.")
        }
    )
    reader = QuoteReader().to(device).eval()
    reader.load_state_dict(load_reader_states(readers, sha(checkpoint))["state"])
    return encoder, reader


@torch.inference_mode()
def encode(encoder, qualified_bars, period):
    if (
        qualified_bars.dtype != BAR
        or qualified_bars.shape != (512,)
        or period not in (1, 5, 15, 60)
    ):
        raise ValueError("Expected 512 qualified BAR records of one native period")
    if np.any(np.diff(qualified_bars["time"]) < period):
        raise ValueError("Overlapping or unordered native-period bars")
    prices = qualified_bars["value"][:, :4]
    op, high, low, close = prices.T
    if (
        not np.isfinite(prices).all()
        or np.any(low <= 0)
        or np.any(low > np.minimum(op, close))
        or np.any(high < np.maximum(op, close))
        or np.max(abs(prices * 10000 - np.rint(prices * 10000))) > 1e-5
    ):
        raise ValueError("Invalid OHLC or unsupported quote precision")
    x = features(qualified_bars[None, :], [period])["x"]
    device = next(encoder.parameters()).device
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        return encoder(torch.from_numpy(x).to(device)).float()


def encode_window(encoder, market, address):
    """Production entry for a window that has already passed the witnessed calendar checks."""
    return encode(encoder, market.get(address, 512), market.runs[address[0]][2])


@torch.inference_mode()
def reconstruct(reader, state, first_open=1.0):
    if state.shape != (1, 768) or not np.isfinite(first_open) or first_open <= 0:
        raise ValueError(
            "Expected one 768-dimensional state and one positive quote anchor"
        )
    anchor = torch.tensor([first_open], device=state.device, dtype=torch.float64)
    return quotes(reader(state), anchor)[0]
