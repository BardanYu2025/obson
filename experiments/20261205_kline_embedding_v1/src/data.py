"""Qualified endpoints, paired causal views and public minute queries."""

import dataclasses
import gzip
import json

import numpy as np
import torch

from .common import ROOT, DESCRIPTION_POOLS, digest, identity, read_json
from .dataset import Corpus, build, snapshot, verify_cache
from .views import block_facts, sample


def open_data(cache, raw):
    fit = read_json(ROOT / "configs/fit_scales.json")
    if not (cache / "catalogue.json").exists():
        build(raw, cache)
    if (
        digest(cache / "catalogue.json") != fit["catalogue"]
        or identity(snapshot()) != fit["snapshot"]
    ):
        raise ValueError("Cache/source fingerprint differs from the frozen release")
    verify_cache(cache, fit["snapshot"])
    return Corpus(cache), {k: np.array(v) for k, v in fit["scales"].items()}


def panel():
    with gzip.open(ROOT / "configs/panels.json.gz", "rt") as stream:
        return json.load(stream)


def minute_rows(s):
    rows = np.flatnonzero((s.period == 0) & (s.age > 0) & (s.age <= 64))
    if len(rows) != 64 or not np.array_equal(s.age[rows], np.arange(64, 0, -1)):
        raise ValueError("Need the complete public 64-address calendar")
    return rows


def minute_queries(endpoint, starts):
    """Public 64-by-10 decoder address table; all times are bar-start local minutes."""
    starts = np.asarray(starts, dtype=np.int64)
    if starts.shape != (64,) or np.any(np.diff(starts) <= 0) or starts[-1] >= endpoint:
        raise ValueError(
            "Expected the 64 chronological minute slots before the endpoint"
        )
    phase = np.arange(64) % 16
    q = np.zeros((64, 10), dtype=np.float32)
    q[:, 0] = np.log1p(np.arange(64, 0, -1))
    q[:, 1] = np.log1p(endpoint - starts)
    q[:, 2:4] = np.log(2)
    q[:, 4] = 1
    q[:, 8] = np.sin(2 * np.pi * phase / 16)
    q[:, 9] = np.cos(2 * np.pi * phase / 16)
    return q


def make_input(s, sh, end):
    """Only visible inputs enter the model. keep target values outside this dict."""
    ends = s.geom[:, 1].astype(int) + end
    segment = sh.segment[ends]
    coarse = np.full((len(ends), 3), -1, dtype=np.int64)
    starts = end + s.geom[:, 0].astype(int) + 1
    full = s.valid & (s.geom[:, 4] == 1) & (sh.segment[starts] == segment)
    for period in (1, 2, 3):
        choices = np.flatnonzero((s.period == period) & full & s.x[:, 9:17].any(1))
        if len(choices):
            offsets = np.searchsorted(ends[choices], ends, side="right") - 1
            picked = choices[offsets.clip(min=0)]
            legal = (s.period < period) & (offsets >= 0) & (segment[picked] == segment)
            coarse[legal, period - 1] = picked[legal]
    rows = minute_rows(s)
    return dict(
        x=s.x,
        context=s.context,
        period=s.period,
        geom=s.geom,
        valid=s.valid,
        coarse=coarse,
        segment=segment.astype(np.int64),
        facts=s.facts,
        rows=rows,
        query=minute_queries(sh.time[end], sh.time[end - 64 : end]),
    )


def second_view(s, stats, rng):
    """Drop one redundant old coarse token fully covered by retained valid minutes."""
    mins = np.flatnonzero((s.period == 0) & s.valid & s.x[:, 9:16].all(1))
    ends = s.geom[mins, 1].astype(int)
    coarse = np.flatnonzero(
        (s.period > 0) & (s.age > 16) & s.valid & s.x[:, 9:16].all(1)
    )
    if not len(coarse):
        return None
    lo = s.geom[coarse, 0].astype(int) + 1
    hi = s.geom[coarse, 1].astype(int)
    count = np.searchsorted(ends, hi, "right") - np.searchsorted(ends, lo)
    candidates = coarse[count == hi - lo + 1]
    if not len(candidates):
        return None
    drop = int(rng.choice(candidates))
    x, valid = s.x.copy(), s.valid.copy()
    x[drop] = 0
    valid[drop] = False
    return dataclasses.replace(
        s, x=x, valid=valid, facts=block_facts(x, s.period, s.block, s.slot, stats)
    ), drop


def mask_pair(sh, end, rng):
    start = end - 64
    if start < 0:
        return None
    good = np.isfinite(sh.bars[0]["v"][start:end, :4]).all(1)
    times = sh.time[start:end]
    legal = np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(good, 8).all(1)
        & (times[7:] - times[:-7] == 7)
        & (sh.segment[start : end - 7] == sh.segment[start + 7 : end])
        & (sh.segment[start + 7 : end] == sh.segment[end])
    )
    left, right = np.where(legal[None, :] - legal[:, None] >= 8)
    if not len(left):
        return None
    i = rng.integers(len(left))
    return (int(start + legal[left[i]]), int(start + legal[right[i]]))


@dataclasses.dataclass
class Example:
    task: str
    primary: dict
    other: dict | None
    truth: np.ndarray
    clean: np.ndarray
    hidden: np.ndarray
    wall: np.ndarray
    anchor: float
    tick: float
    newest: np.ndarray
    previous_anchor: float
    desc: np.ndarray
    horizon: int
    address: tuple


def example(corpus, stats, ticks, seed, step, task, n):
    tasks = ("delta", "similar", "mask", "desc")
    rng = np.random.default_rng([seed, step, tasks.index(task), n])
    horizon = (step - 1 + n) % 3
    pool = DESCRIPTION_POOLS[horizon] if task == "desc" else 0
    for _ in range(2048):
        sid, end = corpus.draw(0, pool, rng)
        sh = corpus.shard(sid)
        tick = ticks.get(str(sid))
        if end < 65 or (task != "desc" and tick is None):
            continue
        prev = float(sh.bars[0]["v"][end - 1, 3])
        if task == "delta" and not (
            sh.flags[end - 1, 0] == 0
            and sh.flags[end - 1, 1]
            and sh.time[end] - sh.time[end - 1] == 1
            and sh.segment[end - 1] == sh.segment[end]
        ):
            continue
        span = mask_pair(sh, end, rng) if task == "mask" else ()
        if span is None:
            continue
        s = sample(sh, end, stats, hidden=span)
        rows = minute_rows(s)
        ok = np.isfinite(s.target[rows, 0]) & np.isfinite(s.physical[rows, :4]).all(1)
        if task != "desc" and not ok.any():
            continue
        extra, drop = None, -1
        if task == "delta":
            extra = make_input(sample(sh, end - 1, stats), sh, end - 1)
        if task == "similar":
            alt = second_view(s, stats, rng)
            if alt is None:
                continue
            aug, drop = alt
            extra = make_input(aug, sh, end)
        return Example(
            task,
            make_input(s, sh, end),
            extra,
            s.physical[rows].copy(),
            ok,
            s.hidden[rows],
            s.geom[rows, 3],
            s.anchor,
            tick or 1.0,
            sh.bars[0]["v"][end, :4].copy(),
            prev,
            s.desc,
            horizon,
            (task, int(sid), int(end), list(span), drop, horizon),
        )
    raise ValueError(f"Insufficient qualified training endpoints for {task}")


def tensor_batch(inputs, device):
    values = {}
    for key in inputs[0]:
        parts = [torch.from_numpy(x[key]) for x in inputs]
        if key in ("facts", "rows", "query"):
            arr = torch.stack(parts)
        else:
            arr = torch.nn.utils.rnn.pad_sequence(
                parts, batch_first=True, padding_value=-1 if key == "coarse" else 0
            )
        if (
            device.type == "cuda"
            and key not in ("facts", "rows", "query")
            and arr.shape[1] < 512
        ):
            pad = arr.new_full(
                (len(parts), 512 - arr.shape[1], *arr.shape[2:]),
                -1 if key == "coarse" else 0,
            )
            arr = torch.cat((arr, pad), 1)
        values[key] = arr.to(device)
    return values
