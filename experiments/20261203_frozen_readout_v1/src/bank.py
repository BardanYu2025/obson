"""Read the pinned source model once and cache detached public states on the locked addresses."""

import gzip
import json
from pathlib import Path
import shutil
import tarfile
import time

import numpy as np
import torch

from .common import ROOT, atomic, digest, identity, json_file, read_json
from .dataset import Corpus, build, snapshot, verify_cache
from .model import StateModel
from .readout import price_paths
from .views import sample


def prepare_data(cache, raw):
    record = read_json(ROOT / "configs/fit_scales.json")
    if not (cache / "catalogue.json").is_file():
        build(raw, cache)
    if digest(cache / "catalogue.json") != record["catalogue"] or record[
        "snapshot"
    ] != identity(snapshot()):
        raise ValueError("Data snapshot or catalogue differs from the frozen study")
    verify_cache(cache, record["snapshot"])
    return Corpus(cache), {k: np.array(v) for k, v in record["scales"].items()}


def source_path(name, pin, previous, archives, inputs):
    relative = Path(pin["checkpoint"]["path"])
    want = pin["checkpoint"]["sha256"]
    live = previous / "runs" / ("path64-" + name) / relative
    cached = inputs / (want + ".pt")
    for path in (live, cached):
        if path.is_file() and digest(path) == want:
            return path
    package = archives / pin["package"]
    if not package.is_file() or digest(package) != pin["package_sha256"]:
        raise FileNotFoundError(
            f"{name} needs verified checkpoint {live} or its verified package {package}"
        )
    with tarfile.open(package, "r|gz") as tar:
        for item in tar:
            if item.name == "run/" + relative.as_posix() and item.isfile():
                with atomic(cached) as tmp:
                    with tmp.open("wb") as out:
                        shutil.copyfileobj(tar.extractfile(item), out, 1 << 20)
                    if digest(tmp) != want:
                        raise ValueError("Parent checkpoint digest failed")
                return cached
    raise ValueError("No pinned source member in stage package")


def frozen_parent(name, path, pin, stats, device):
    if digest(path) != pin["checkpoint"]["sha256"]:
        raise ValueError("Source checkpoint was changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["run"] != pin["run"] or state["step"] != 5000:
        raise ValueError("Wrong parent run or step")
    model = StateModel(name.split("-")[0], stats)
    model.load_state_dict(state["model"], strict=True)
    return model.requires_grad_(False).eval().to(device)


def fields(s):
    ix = np.flatnonzero((s.period == 0) & (s.age >= 1) & (s.age <= 64))
    if (
        len(ix) != 64
        or not np.array_equal(s.age[ix], np.arange(64, 0, -1))
        or not np.isfinite(s.target[ix, 0]).all()
    ):
        raise ValueError("Incomplete frozen minute window")
    if not np.array_equal(
        s.block[ix], np.repeat([3, 2, 1, 0], 16)
    ) or not np.array_equal(s.slot[ix], np.tile(np.arange(16), 4)):
        raise ValueError("P3 projection addresses disagree")
    return ix


@torch.no_grad()
def source_probe(model, corpus, stats, device, name):
    expected = read_json(ROOT / "configs/probes.json")
    examples, single_states = [], []
    for (sid, row), ref in zip(
        expected["previous_addresses"], expected["source_ohlc_errors"][name]
    ):
        s = sample(corpus.shard(sid), row, stats)
        ix = fields(s)
        z = model.encode(s)
        examples.append(s)
        single_states.append(z)
        q = torch.as_tensor(s.query[ix], device=device)[None]
        wall = torch.as_tensor(s.geom[ix, 3], device=device)[None]
        deployed, direct = price_paths(model, model.history, z, q, wall)
        old, prior, _ = model.read(z, s.query, s.period, s.current, s.block, s.slot, ix)
        from .path_loss import log_ohlc

        torch.testing.assert_close(deployed[0], log_ohlc(old), rtol=1e-5, atol=2e-7)
        torch.testing.assert_close(direct[0], log_ohlc(prior), rtol=1e-5, atol=2e-7)
        pred = deployed[0].cpu().numpy()
        err = np.abs(np.exp(pred) * s.anchor / s.physical[ix, :4] - 1).mean(0)
        np.testing.assert_allclose(err, ref, rtol=1e-3, atol=3e-7)
    torch.testing.assert_close(
        model.encode(examples), torch.cat(single_states), rtol=1e-4, atol=2e-5
    )


@torch.no_grad()
def encode_chunk(model, corpus, stats, rows, split, tick_table, batch_size):
    items = {
        k: [] for k in ("state", "query", "wall", "truth", "anchor", "tick", "week")
    }
    for start in range(0, len(rows), batch_size):
        samples = []
        for sid, row, week in rows[start : start + batch_size]:
            sh = corpus.shard(sid)
            if sh.flags[row, 0] != split or int((sh.trade_day[row] + 3) // 7) != week:
                raise ValueError("Wrong split or market week")
            s = sample(sh, row, stats)
            ix = fields(s)
            items["query"].append(s.query[ix])
            items["wall"].append(s.geom[ix, 3].astype(np.int32))
            items["truth"].append(s.physical[ix, :4])
            items["anchor"].append(s.anchor)
            items["tick"].append(tick_table[str(sid)] if split else 0.0)
            items["week"].append(week)
            samples.append(s)
        items["state"].extend(model.encode(samples).cpu().numpy())
    data = {k: np.asarray(v) for k, v in items.items()}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Invalid state or complete-window inputs")
    return data


def banks(model, corpus, stats, name, folder, run_key, design):
    panels = json.loads(gzip.decompress((ROOT / "configs/panels.json.gz").read_bytes()))
    result = {}
    clock = folder / "encoding-clock.json"
    used = read_json(clock)["seconds"] if clock.exists() else 0.0
    limit = design["bank_hours_per_state"] * 3600
    if used > limit:
        raise TimeoutError("Frozen-state preparation time cap reached")
    for split, label in enumerate(("fit", "decision")):
        rows = panels[label]
        if len(rows) != design[label + "_windows"]:
            raise ValueError("Panel size mismatch")
        pieces = []
        for start in range(0, len(rows), 256):
            path = folder / label / f"{start:06d}.npz"
            receipt = path.with_suffix(".json")
            key = identity([run_key, label, start, rows[start : start + 256]])
            if not receipt.exists():
                started = time.monotonic()
                try:
                    data = encode_chunk(
                        model,
                        corpus,
                        stats,
                        rows[start : start + 256],
                        split,
                        panels["tick_by_source"],
                        design["encode_batch"],
                    )
                finally:
                    used += time.monotonic() - started
                    json_file(clock, {"seconds": used})
                if used > limit:
                    raise TimeoutError("Frozen-state preparation time cap reached")
                with atomic(path) as tmp, tmp.open("wb") as out:
                    np.savez(out, **data)
                json_file(receipt, {"key": key, "sha256": digest(path)})
                print(
                    f"{name} {label} states {min(start + 256, len(rows))}/{len(rows)}",
                    flush=True,
                )
            proof = read_json(receipt)
            if proof["key"] != key or digest(path) != proof["sha256"]:
                raise ValueError(f"Wrong cached state bank: {path}")
            with np.load(path, allow_pickle=False) as arrays:
                pieces.append({k: arrays[k] for k in arrays.files})
        result[label] = {
            k: torch.from_numpy(np.concatenate([d[k] for d in pieces]))
            for k in pieces[0]
        }
    return result
