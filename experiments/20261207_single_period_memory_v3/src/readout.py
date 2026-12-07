"""Fit the same position-conditioned quote reader after freezing each representation."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import DESIGN, atomic
from .data import batch


def save_reader_states(path, readers, checkpoint_digest):
    with atomic(path) as temp:
        torch.save(
            {
                "checkpoint_sha256": checkpoint_digest,
                "states": {k: reader.state_dict() for k, reader in readers.items()},
            },
            temp,
        )


def load_reader_states(path, checkpoint_digest):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("checkpoint_sha256") != checkpoint_digest:
        raise ValueError("Readers are not bound to this training checkpoint")
    return payload["states"]


class QuoteReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.state = nn.Sequential(nn.Linear(768, 96), nn.SiLU(), nn.Linear(96, 768))
        self.position = nn.Parameter(torch.randn(512, 768) * 0.12)
        self.out = nn.Sequential(nn.Linear(768, 96), nn.SiLU(), nn.Linear(96, 4))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z):
        a = (z + self.state(self.norm(z)))[:, None, :]
        v = self.out(F.silu(a * (1 + self.position) + self.position))
        return torch.stack(
            (v[..., 0], F.softplus(v[..., 1]), F.softplus(v[..., 2]), v[..., 3]), -1
        )


def targets(raw):
    o, h, low, c = raw[..., :4].unbind(-1)
    r = torch.zeros_like(c)
    r[:, 1:] = torch.log(c[:, 1:] / c[:, :-1])
    return 10000 * torch.stack(
        (
            torch.log(c / o),
            (h - torch.maximum(o, c)) / o,
            (torch.minimum(o, c) - low) / o,
            r,
        ),
        -1,
    )


def quotes(pred, anchor):
    """One external opening quote per window; no intermediate oracle closes."""
    body = pred[..., 0].double() * 1e-4
    ret = pred[..., 3].double() * 1e-4
    logc = torch.cumsum(torch.cat((body[:, :1], ret[:, 1:]), dim=1), dim=1)
    c = anchor.double()[:, None] * torch.exp(logc)
    o = c * torch.exp(-body)
    high = torch.maximum(o, c) + o * (pred[..., 1].double() * 1e-4)
    low = torch.maximum(
        torch.minimum(o, c) - o * (pred[..., 2].double() * 1e-4), o * 1e-10
    )
    return torch.stack((o, high, low, c), -1)


def compress(x, mode):
    # Same 768 float32 scalars: 64 consecutive 8-bar means of the 12 encoder inputs.
    if mode == "activity":
        x = x.clone()
        x[:, :, [0, 1, 2, 3, 7, 11]] = 0
    return x.reshape(len(x), 64, 8, 12).mean(2).flatten(1)


@torch.no_grad()
def representations(market, panel, encoder, device):
    outs = {k: [] for k in ("state", "linear", "activity")}
    truth = []
    for i in range(0, len(panel), 8):
        addrs = panel[i : i + 8]
        x = batch(market, addrs, False, device)["x"]
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            outs["state"].append(encoder(x).float().cpu())
        for mode in ("linear", "activity"):
            outs[mode].append(compress(x, mode).cpu())
        truth.extend(market.get(a, 512)["value"][:, :4] for a in addrs)
    return {k: torch.cat(v) for k, v in outs.items()}, torch.from_numpy(np.stack(truth))


def fit_reader(z, truth, periods, device, seed):
    torch.manual_seed(seed)
    reader = QuoteReader().to(device)
    opt = torch.optim.AdamW(
        reader.parameters(), lr=DESIGN["readout_lr"], weight_decay=0.01
    )
    labels = targets(truth.double()).float()
    rng = np.random.default_rng(3812)
    groups = [np.flatnonzero(periods == p) for p in sorted(set(periods))]
    for step in range(DESIGN["readout_steps"]):
        ix = np.array(
            [
                rng.choice(groups[(step + i) % len(groups)])
                for i in range(DESIGN["readout_batch"])
            ]
        )
        pred = reader(z[ix].to(device))
        target = labels[ix].to(device)
        local = (
            3 * F.smooth_l1_loss(pred[..., :3], target[..., :3])
            + F.smooth_l1_loss(pred[:, 1:, 3], target[:, 1:, 3])
        ) / 4

        def path(v):
            return torch.cat((v[:, :1, 0], v[:, 1:, 3]), 1).cumsum(1)

        loss = local + 0.1 * F.smooth_l1_loss(path(pred), path(target))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(reader.parameters(), 5, error_if_nonfinite=True)
        opt.step()
    return reader.eval()


@torch.no_grad()
def predict(reader, z, anchor, device):
    outputs = []
    for i in range(0, len(z), 16):
        pred = reader(z[i : i + 16].to(device)).cpu()
        outputs.append(quotes(pred, anchor[i : i + 16]))
    result = torch.cat(outputs).numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite frozen reconstruction")
    return result
