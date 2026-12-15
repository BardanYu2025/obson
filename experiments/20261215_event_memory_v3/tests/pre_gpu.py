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


def price_controls(train, m):
    # Arithmetic only. Fixed, nonoverlapping one-minute training windows. No scoring on development.
    from src.single import compact, expand, bridge, closes, profiles, location

    index = np.random.default_rng(5513).choice(len(train["addr"]), 2048, replace=False)
    rows = train["addr"][index]
    actual = np.stack([m.get(a, 512)["value"][:, :4] for a in rows])
    code = compact(actual)
    decoded = expand(code, actual[:, 0, 0])
    c = closes(actual)
    observed = profiles(actual[:, :, 3])

    def assess(v, turns):
        err = bridge(v) - bridge(c)
        n = int(turns.sum())
        h = int((observed & turns).sum())
        return dict(
            path_mae=float(abs(err[:, :-1]).mean()),
            close_mae=float(abs(c - v).mean()),
            step_mae=float(abs(np.diff(c - v, axis=1)).mean()),
            expected_hits=float(location(observed, turns)[1].sum()),
            hits=h,
            calls=n,
            precision=h / n if n else None,
            recall=h / int(observed.sum()),
        )

    # Deliberately specialized close-only codec. Preserve the deadband category and
    # quantize the magnitude. No absolute close, peak labels or anchor in the code.
    from src.score import directions
    from src.common import EVALUATION

    sign = np.stack(
        [
            directions(np.r_[x[0, 0], x[:, 3]], EVALUATION["turn_deadband_log_bp"])
            for x in actual
        ]
    )
    dc = np.abs(np.diff(c, axis=1, prepend=0))
    lut = np.r_[0.0, np.geomspace(0.51, 1000.0, 127)]
    # sign determines the deadband independently of the magnitude lookup.
    index = np.searchsorted((lut[1:-1] + lut[2:]) / 2, dc) + 1
    codes = (index * sign).astype(np.int8)
    assert codes[0].nbytes == 512
    delta = np.cumsum(np.sign(codes) * lut[np.abs(codes)], axis=1)
    calls = profiles(np.exp(delta / 1.0e4))
    np.testing.assert_array_equal(calls, observed)
    line = c[:, -1:] * np.arange(1, 513) / 512
    rev = line.copy()
    rev[:, :-1] += bridge(c)[:, -2::-1]
    assert np.allclose(rev[:, -1], c[:, -1])
    return dict(
        train_windows=len(rows),
        address_sha=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
        observed_turns=int(observed.sum()),
        code_bytes=code[0].nbytes,
        compact=assess(closes(decoded), profiles(decoded[:, :, 3])),
        specialized_close_only=assess(delta, calls),
        oracle_endpoints_line=assess(line, profiles(np.exp(line / 1.0e4))),
        oracle_interior_reversed=assess(rev, profiles(np.exp(rev / 1.0e4))),
    )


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
        price_controls=price_controls(train, m),
    )
    save_json(out / "evidence.json", info)
    print(json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    main()
