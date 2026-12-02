"""Bind a completed development review to its evaluated cases and every detailed file."""

import json
from collections import Counter

from .common import HORIZONS, digest, read_json


def development_files(folder, step, count, natural):
    files = ["summary.json", "direction64.json"]
    if natural:
        files.append("direction64-natural.json")
    filename = f"evaluations/split-2-step-{step:07d}.jsonl"
    files.append(filename)
    summary = read_json(folder / "summary.json")
    expected = {(0, None): count, (1, None): count, **{(2, h): count for h in HORIZONS}}
    for case in summary["unavailable_tasks"]:
        expected.pop((case["task"], case["horizon_minutes"]))
    seen = Counter()
    with (folder / filename).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != 2:
                raise ValueError("Unexpected split in development evidence")
            task = row["task"]
            key = (task, row.get("horizon_minutes"))
            if task == 0:
                files.append(
                    f"historical-queries/{seen[key]:04d}-{row['source']}-{row['row']}.npz"
                )
            seen[key] += 1
    if seen != expected:
        raise ValueError("Incomplete development cases")
    return {f: digest(folder / f) for f in files}


def current_review(run, step, count, natural):
    marker = run / "development-review.json"
    try:
        info = read_json(marker)
        if info["last_checkpoint"] != read_json(run / "checkpoints.json")["last"]:
            return None
        folder = run / info["review"]
        if folder.resolve().parent != (run / "reviews").resolve():
            return None
        if development_files(folder, step, count, natural) == info["files"]:
            return folder
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None
