"""Deployment helpers. Only prequalified single-run addresses from Market are accepted."""

import numpy as np
import torch

from .model import Encoder, PriceDecoder, scale_view
from .prices import inputs, quotes


def load_encoder(file, device):
    model = Encoder()
    state = torch.load(file, map_location="cpu", weights_only=True)
    if any(k.endswith(".ff.router.weight") for k in state):
        model.enable_experts()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_price_head(file, device):
    model = PriceDecoder()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def features(market, rows, device):
    if any(i < 0 or j < 0 or market.runs[i][2] not in (1, 5, 15) for i, j in rows):
        raise ValueError("Invalid address")
    bars = np.stack([market.get(a, 512) for a in rows])
    per = [market.runs[i][2] for i, _ in rows]
    return (
        torch.as_tensor(inputs(bars, per), device=device),
        torch.tensor(bars["time"].copy(), device=device, dtype=torch.long),
        torch.tensor(per, device=device),
    )


@torch.no_grad()
def encode(encoder, market, rows, device, scale=None, chunk=8):
    result = []
    for start in range(0, len(rows), chunk):
        x, t, p = features(market, rows[start : start + chunk], device)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            z = (
                encoder(x, t, p)
                if scale is None
                else encoder.branch(x, t, p, scale)[1][:, 0]
            )
        result.append(z.half().cpu().numpy())
    out = np.concatenate(result)
    s = out if scale else out[:, 28:]
    if (
        not np.isfinite(out).all()
        or (np.linalg.norm(s[..., :192].astype(float), axis=-1) < 0.99).any()
    ):
        raise FloatingPointError("Invalid or collapsed stored state")
    return out


def search(query, bank, strength=False):
    """Same version, scale and period only. Apply history eligibility before ranking."""
    if (
        query.shape[-1] != 256
        or bank.shape[-1] != 256
        or query.ndim != 2
        or bank.ndim != 2
    ):
        raise ValueError("Supply individual scale rows, not flattened memory")
    for v in (query, bank):
        if (
            not np.isfinite(v).all()
            or (np.linalg.norm(v[:, :192].astype("f4"), axis=1) == 0).any()
        ):
            raise ValueError("Undefined shape coordinates")
    a, b = [scale_view(torch.as_tensor(x).float()) for x in (query, bank)]
    if strength:
        return (torch.cdist(a[:, 192:], b[:, 192:]) / 8).numpy()
    return (1 - a[:, :192] @ b[:, :192].T).numpy()


@torch.no_grad()
def decode(decoder, stored, anchor, device, chunk=8):
    if stored.shape[1:] != (32, 256) or len(anchor) != len(stored):
        raise ValueError("Full memory and anchor required")
    out = []
    anchor = np.array(anchor, dtype="f8", copy=True).reshape(-1)
    if len(anchor) != len(stored) or not (np.isfinite(anchor) & (anchor > 0)).all():
        raise ValueError("One positive first open per memory")
    for i in range(0, len(anchor), chunk):
        z = torch.as_tensor(stored[i : i + chunk], device=device).float()
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            fields = decoder(z)[0]
        price = quotes(fields, torch.as_tensor(anchor[i : i + chunk], device=device))
        out.append(price.cpu().numpy())
    result = np.concatenate(out)
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise FloatingPointError("Invalid quotes")
    return result


def reconstruct(net, market, rows, anchor, device, return_states=False):
    z = encode(net.encoder, market, rows, device)
    result = decode(net.decoder, z, anchor, device)
    if return_states:
        return result, z
    return result
