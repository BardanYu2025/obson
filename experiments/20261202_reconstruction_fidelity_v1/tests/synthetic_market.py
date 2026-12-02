import json
import numpy as np
import torch
import pytest

from src.dataset import Corpus, make_shard
from src.model import StateModel


def market():
    t = int(np.datetime64("2022-07-04T21:00", "m").astype(int)) + np.arange(330)
    k = np.arange(len(t))
    c = 100 + 0.008 * k + 0.05 * np.sin(k * 0.61)
    o = np.r_[c[0], c[:-1]] + 0.006 * np.cos(k)
    raw = np.column_stack(
        (
            o,
            np.maximum(o, c) + 0.02,
            np.minimum(o, c) - 0.03,
            c,
            k % 17,
            k + 400,
            k + 403,
        )
    )
    return t, raw


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    folder = tmp_path_factory.mktemp("corpus")
    times, raw = market()
    groups, _ = make_shard(
        folder / "s0000",
        {
            "id": 0,
            "product": "ag",
            "contract": "SHFE.ag202312",
            "symbol": "SHFE.ag2312",
        },
        times,
        raw,
        times,
        np.unique(times // 1440),
        np.ones_like(np.unique(times // 1440)),
    )
    (folder / "catalogue.json").write_text(json.dumps({"groups": groups}))
    return Corpus(folder)


def small(arm, stats, seed=42):
    torch.manual_seed(seed)
    return StateModel(arm, stats, width=168, heads=3, ffn=48, layers=2, film_width=24)
