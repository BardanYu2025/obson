"""Deployment helpers. Only prequalified single-run addresses from Market are accepted."""

import numpy as np
import torch

from .geometry import SCALES
from .model import Encoder, PriceDecoder
from .prices import quotes


def load_encoder(file, device):
    archive = torch.load(file, map_location="cpu", weights_only=True)
    model = Encoder(archive["arm"])
    model.load_state_dict(archive["state"], strict=True)
    return model.to(device).eval()


def load_price_head(file, device):
    model = PriceDecoder()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def features(market, rows, device):
    if any(i < 0 or j < 0 or market.runs[i][2] not in (1, 5, 15) for i, j in rows):
        raise ValueError("Invalid address")
    bars = np.stack([market.get(a, 512) for a in rows])
    return torch.tensor(np.log(bars["value"][..., :4]) * 1e4, device=device)


@torch.no_grad()
def encode(encoder, market, rows, device, scale=None, chunk=8):
    if scale is not None and scale not in SCALES:
        raise ValueError("Invalid deployment scale")
    result = []
    for start in range(0, len(rows), chunk):
        x = features(market, rows[start : start + chunk], device)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            z = encoder(x) if scale is None else encoder.interval(x[:, -scale:])
        result.append(z.half().cpu().numpy())
    out = np.concatenate(result)
    if (
        not np.isfinite(out).all()
        or (np.linalg.norm(out[..., :192].astype("f4"), axis=-1) < 0.01).any()
    ):
        raise FloatingPointError("Unusable memory")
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
    a, b = [
        torch.nn.functional.normalize(torch.as_tensor(x[:, :192]).float(), dim=1)
        if not strength
        else torch.as_tensor(x).float()
        for x in (query, bank)
    ]
    if strength:
        return (torch.cdist(a[:, 192:], b[:, 192:]) / 8).numpy()
    return (1 - a[:, :192] @ b[:, :192].T).numpy()


@torch.no_grad()
def decode(decoder, stored, anchor, device, chunk=8):
    single = stored.shape[1:] == (256,)
    if not single and stored.shape[1:] != (32, 256):
        raise ValueError("Supply the 512-bar row or the full memory")
    if not np.isfinite(stored).all():
        raise ValueError("Nonfinite memory")
    out = []
    anchor = np.array(anchor, dtype="f8", copy=True).reshape(-1)
    if len(anchor) != len(stored) or not (np.isfinite(anchor) & (anchor > 0)).all():
        raise ValueError("One positive first open per memory")
    for i in range(0, len(anchor), chunk):
        z = torch.as_tensor(stored[i : i + chunk], device=device).float()
        fields = decoder(z, root_only=single)[0]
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
