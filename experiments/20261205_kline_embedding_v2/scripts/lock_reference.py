"""Reproduce the small training-unit, fit-monitor and P3 score manifests offline."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from src.common import ROOT, digest, json_file, read_json
from src.evaluation import score
from src.dataset import Corpus
from src.sampling import TrainingCorpus
from src.train import panel_fingerprint


def main():
    parser = argparse.ArgumentParser()
    for name in ("metadata", "cache", "prices", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = ROOT / "configs"
    if (
        digest(args.cache / "catalogue.json")
        != read_json(cfg / "fit_scales.json")["catalogue"]
    ):
        raise ValueError("Unrecognized data cache")
    with gzip.open(cfg / "snapshot.json.gz", "rt") as stream:
        files = json.load(stream)["files"]
    quotes = {}
    with args.metadata.open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            if r["ins_class"] == "FUTURE" and all(
                r[k] for k in ("delivery_year", "delivery_month", "price_tick")
            ):
                key = (
                    r["instrument_id"],
                    int(float(r["delivery_year"])),
                    int(float(r["delivery_month"])),
                )
                tick = float(r["price_tick"])
                if (
                    not np.isfinite(tick)
                    or tick <= 0
                    or quotes.setdefault(key, tick) != tick
                ):
                    raise ValueError("Ambiguous/invalid contract quote unit")
    missing = offgrid = eligible = 0
    ticks = {}
    counts = np.zeros(3, dtype=np.int64)
    for r in files:
        sid = r["id"]
        tick = quotes.get(
            (r["symbol"], int(r["contract"][-6:-2]), int(r["contract"][-2:]))
        )
        if tick is None:
            missing += 1
            continue
        folder = args.cache / f"s{sid:04d}"
        flags = np.load(folder / "flags.npy", mmap_mode="r")
        fit = (flags[:, 0] == 0) & (flags[:, 1] > 0)
        if not fit.any():
            continue
        prices = np.load(folder / "1.npy", mmap_mode="r")["v"][:, :4]
        units = prices[fit] / tick
        if np.max(np.abs(units - np.rint(units))) > 1e-6:
            offgrid += 1
            continue
        ticks[str(sid)] = tick
        times = np.load(folder / "time.npy", mmap_mode="r")
        seg = np.load(folder / "segment.npy", mmap_mode="r")
        ok = (
            fit[2:]
            & fit[1:-1]
            & fit[:-2]
            & (times[2:] - times[:-2] == 2)
            & (seg[2:] == seg[:-2])
        )
        d = np.sign(np.diff(prices[:, 3]))
        labels = ((d[:-1] > 0) & (d[1:] < 0)).astype(int) + 2 * (
            (d[:-1] < 0) & (d[1:] > 0)
        ).astype(int)
        counts += np.bincount(labels[ok], minlength=3)
        eligible += int(fit.sum())
    weights = 1 / np.sqrt(counts)
    weights /= np.average(weights, weights=counts)
    json_file(
        args.out / "fit_targets.json",
        dict(
            metadata_sha256=digest(args.metadata),
            ticks=ticks,
            missing_contract_metadata=missing,
            training_shards_off_grid=offgrid,
            qualified_train_endpoints=eligible,
            turn_class_counts=counts.tolist(),
            turn_class_weights=weights.tolist(),
            price_scale=read_json(cfg / "path_scales.json")["sd"][3],
        ),
    )
    training = TrainingCorpus(Corpus(args.cache), ticks)
    json_file(args.out / "training_pools.json", training.summary())
    with gzip.open(cfg / "panels.json.gz", "rt") as f:
        panels = json.load(f)
    monitor = []
    for sid, end, w in panels["fit"]:
        if str(sid) not in ticks or end < 65:
            continue
        folder = args.cache / f"s{sid:04d}"
        seg = np.load(folder / "segment.npy", mmap_mode="r")
        bars = np.load(folder / "1.npy", mmap_mode="r")["v"][end - 64 : end, :4]
        if (
            seg[end - 64] == seg[end]
            and np.isfinite(bars).all()
            and np.ptp(bars[:, 3]) > 0
        ):
            monitor.append([sid, end, w])
        if len(monitor) == 32:
            break
    if len(monitor) != 32:
        raise ValueError("Insufficient fit-monitor support")
    json_file(
        args.out / "fit_monitor.json",
        dict(
            decision=monitor,
            tick_by_source={str(s): ticks[str(s)] for s, _, _ in monitor},
        ),
    )
    if (
        digest(args.prices)
        != "34cd7176ae9cee881f5945803929777fc98dc5415d53d2f75f10a0744e995efb"
    ):
        raise ValueError("Unrecognized fixed-P3 reference")
    keys = [
        "source",
        "row",
        "week",
        "anchor",
        "tick",
        "endpoint_minute",
        "wall",
        "truth",
    ]
    with np.load(args.prices, allow_pickle=False) as a:
        refs = {
            str(s): score(
                a[f"P3-{s}-fixed"],
                a["truth"],
                a["wall"],
                a["anchor"],
                a["tick"],
                a["week"],
                read_json(cfg / "design.json"),
            )
            for s in (42, 43)
        }
        fp = panel_fingerprint(a)
    json_file(
        args.out / "reference.json",
        dict(
            prices_sha256=digest(args.prices),
            panel_keys=keys,
            panel_sha256=fp,
            scores=refs,
        ),
    )


if __name__ == "__main__":
    main()
