import inspect

import numpy as np
import pytest
import torch

from src.baseline import dct_fields
from src.common import DESIGN
from src.data import Market
from src.inference import encode_prices
from src.loss import per_window
from src.model import Learner
from src.prices import batch, inputs, quotes, targets, turning_edges
from src.prepare import BAR
from src.runtime import update, write_checkpoint, read_checkpoint

torch.set_num_threads(2)


def fixture():
    rng = np.random.default_rng(722)
    rows = np.zeros(1536, dtype=BAR)
    rows["time"] = 16000000 + np.arange(len(rows))
    o = 800 + np.cumsum(rng.choice([-1, 0, 1], len(rows)))
    c = o + rng.choice([-1, 0, 1], len(rows))
    rows["value"][:, :4] = np.column_stack(
        (o, np.maximum(o, c) + 1, np.minimum(o, c) - 2, c)
    )
    m = Market.__new__(Market)
    m.runs = [["x", "x1", 1, "train", 0, len(rows)]]
    m.bars = rows
    return m


def tiny(arm="local", loss_weights=None):
    return Learner(
        {
            **DESIGN,
            "width": 24,
            "layers": 2,
            "heads": 3,
            "ff_width": 48,
            "state": 32,
            "decoder_width": 24,
            "decoder_layers": 2,
            "decoder_heads": 3,
            "decoder_ff": 48,
            "address_channels": 4,
            "similarity_width": 8,
        },
        arm=arm,
        loss_weights=loss_weights,
    )
