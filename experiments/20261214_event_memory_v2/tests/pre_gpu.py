"""After release: CPU data qualification and train-only arithmetic rehearsal.
No neural inference/training. No development scores or final-partition queries.
"""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from src.cli import market, data_check
from src.panel import panel
from src.same_window import switches, score_question, cases
from src.challenges import reference_features, challenge
from src.common import DESIGN, release, release_commit, save_json, ROOT
from src.train import steps_to_hash
from src.topics import Sampler


def rehearsal(train):
    # Cut on 512-bar supports, before selecting the label. No window spans the cut.
    cut = np.sort(train["end"])[int(0.7 * len(train["end"]))]
    parts = [
        {key: v[mask] for key, v in train.items()}
        for mask in (train["end"] < cut, train["start"] > cut)
    ]
    assert parts[0]["end"].max() < parts[1]["start"].min()
    expected = {}
    for label, p in zip(("train", "development"), parts, strict=True):
        expected[label] = {
            "64_" + k: dict(
                sha256=hashlib.sha256(a.astype("<i8").tobytes()).hexdigest()
            )
            for k, a in challenge(p["ohlc"]).items()
        }
    result = {
        "cut_minute": int(cut),
        "earlier": len(parts[0]["end"]),
        "later": len(parts[1]["end"]),
        "tasks": {},
    }
    for c in cases(*parts, expected):
        row = dict(support=len(c["ids"]), training_examples=len(c["fit"]))
        if c["name"] == "recurrence":
            a = reference_features(parts[0]["ohlc"], 64, c["fit"])
            b = reference_features(parts[1]["ohlc"], 64, c["ids"])
            binary, counts, positions = score_question(c, {k: (a[k], b[k]) for k in a})
            row["arithmetic_only"] = {}
            for k in a:
                y = c["count"]
                mask = binary[k] == c["target"]
                hit, packed = positions[k]
                recovered = np.unpackbits(packed, axis=1, count=62).astype(bool)
                assert np.array_equal(
                    (recovered & c["centers"][:, 1:]).sum(1) / recovered.sum(1), hit
                )
                row["arithmetic_only"][k] = dict(
                    count_mae=float(np.abs(counts[k] - y).mean()),
                    position_hit=float(hit.mean()),
                    correct_flag=int(mask.sum()),
                    also_correct_count=int(((np.rint(counts[k]) == y) & mask).sum()),
                )
            row["median_mae"] = float(np.abs(counts["median"] - c["count"]).mean())
            row["position_prior_hit"] = float(positions["prior"][0].mean())
        result["tasks"][c["name"]] = row
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    identity = release()
    commit = release_commit()
    out = ROOT / "runs" / "pre_gpu"
    out.mkdir(exist_ok=True, parents=True)
    m = market(out, args.source)
    data_check(m, out)
    stream = steps_to_hash(Sampler(m), DESIGN["updates"])
    if stream != DESIGN["expected_exposure_sha256"]:
        raise ValueError("Different addresses")
    panels = [panel(m, split) for split in ("train", "development")]
    # Check only frozen addresses, threshold labels and timestamp indexing on development.
    inventory = []
    for c in cases(*panels, json.loads((ROOT / "configs/challenges.json").read_text())):
        inventory.append(
            dict(
                question=c["name"],
                train=len(c["fit"]),
                dev=len(c["ids"]),
                blocks=len(np.unique(c["blocks"])),
            )
        )
    train = panels[0]
    del panels
    count, masks = switches(train["ohlc"])
    assert np.all(count[count >= 0] == masks[count >= 0].sum(1))
    info = dict(
        scope="train-internal arithmetic only, no neural scores; development support only",
        release=identity,
        commit=commit,
        catalog=m.receipt,
        stream=stream,
        inventory=inventory,
        training_rehearsal=rehearsal(train),
    )
    save_json(out / "evidence.json", info)
    print(json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    main()
