"""Conditional common, uncorrected historical decoder on four fixed state encoders."""

import numpy as np
import torch
from torch import nn

from .common import atomic, json_file
from .metrics import measured_error
from .model import Decoder, physical_output
from .objective import history_loss, query_weights, rate, readings
from .views import sample


class DirectProbe(nn.Module):
    def __init__(self, dimension, width, stats):
        super().__init__()
        self.decoder = Decoder(dimension, width)
        for key in ("y_mu", "y_sd", "delta"):
            self.register_buffer(key, torch.as_tensor(stats[key], dtype=torch.float64))

    def read(self, z, query, period, current, block, slot, requested):
        table, inverse = np.unique(requested, return_inverse=True)
        q = torch.as_tensor(query[table], device=z.device)
        answer = physical_output(
            self.decoder(z, q[None])[0],
            torch.as_tensor(period[table], device=z.device),
            torch.as_tensor(current[table], device=z.device),
            self.y_mu,
            self.y_sd,
        )
        rows = answer[torch.as_tensor(inverse, device=z.device)]
        return rows, rows, len(table)


def run_probe(folder, pairs, states, corpus, stats, config, device, check_budget):
    from .frozen import standard, standardized_input

    folder.mkdir(exist_ok=True)
    mu, sd = standard(states[0])
    features = {
        split: torch.as_tensor(
            standardized_input(data, mu, sd).astype("f4"), device=device
        )
        for split, data in states.items()
    }
    seed, steps = config["seed"], config["steps"]
    torch.manual_seed(seed)
    head = DirectProbe(len(mu), config["width"], stats).to(device)
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in head.parameters() if p.ndim >= 2],
                "weight_decay": 0.01,
            },
            {
                "params": [p for p in head.parameters() if p.ndim < 2],
                "weight_decay": 0.0,
            },
        ],
        lr=config["lr"],
        betas=(0.9, 0.95),
        foreach=False,
    )
    start = 0
    checkpoint = folder / "head.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not np.array_equal(mu, saved["mean"].numpy()) or not np.array_equal(
            sd, saved["sd"].numpy()
        ):
            raise ValueError("Direct probe input changed")
        head.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start = saved["step"]
    for step in range(start + 1, steps + 1):
        check_budget()
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = rate(step, steps, config["lr"])
        rng = np.random.default_rng([seed, step])
        batch = config["endpoints_per_step"]
        for i in rng.integers(len(pairs[0]), size=batch):
            sid, row = pairs[0][i]
            s = sample(corpus.shard(sid), row, stats)
            loss, _ = history_loss(head, features[0][i : i + 1], s, 0, rng)
            (loss / batch).backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == steps or step % 25 == 0:
            with atomic(checkpoint) as tmp:
                torch.save(
                    {
                        "step": step,
                        "mean": torch.tensor(mu),
                        "sd": torch.tensor(sd),
                        "model": head.state_dict(),
                        "optimizer": opt.state_dict(),
                    },
                    tmp,
                )
    rows = []
    with torch.no_grad():
        for i, (sid, row) in enumerate(pairs[2]):
            s = sample(corpus.shard(sid), row, stats)
            values = (
                readings(head, features[2][i : i + 1], s, np.arange(len(s.x)))[0]
                .cpu()
                .numpy()
            )
            squared = (
                (values[:, :2] - s.target[:, :2]) / stats["y_sd"][s.period, :2]
            ) ** 2
            w = query_weights(s)
            record = [
                measured_error(squared[:, k], np.isfinite(s.target[:, k]), w)
                for k in (0, 1)
            ]
            rows.append(
                {
                    "source": sid,
                    "row": row,
                    "mse": [a for a, _ in record],
                    "failed": [b for _, b in record],
                }
            )
    terms = []
    for k in (0, 1):
        valid = [r["mse"][k] for r in rows if r["mse"][k] is not None]
        terms.append(
            float(np.mean(valid))
            if valid and not any(r["failed"][k] for r in rows)
            else None
        )
    json_file(
        folder / "development.json",
        {
            "R": float(np.mean(terms)) if None not in terms else None,
            "path_adjacent": terms,
            "cases": rows,
        },
    )
