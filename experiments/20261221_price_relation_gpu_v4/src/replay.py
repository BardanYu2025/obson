"""Clean process launched from extracted code, with no source checkout dependency."""

import sys
from pathlib import Path
import numpy as np
import torch
from .identity import read, release, check, sha
from .delivery import restore, witness, extra_update
from .runtime import device_setup
from .calibration import validate, locked


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    root = Path(sys.argv[1])
    plan = read(root / "plan.json")
    for name, s in read(root / "manifest.json").items():
        check(root / name, s)
    check(root / "plan.json", read(root / "plan-receipt.json"))
    check(root / "addresses.npz", plan["addresses"])
    assert release() == plan["source"]["release"]
    if sys.argv[2:] == ["synthetic"]:
        assert plan["synthetic"] is True
        device = torch.device("cpu")
        torch.set_num_threads(1)
    else:
        assert not sys.argv[2:] and plan["synthetic"] is False
        device = device_setup()
    state = root / "state"
    spec = read(state / "expected.json")
    if not plan["synthetic"]:
        with np.load(root / "addresses.npz", allow_pickle=False) as addr:
            validate(
                plan["calibration"],
                {s: addr[f"plan-{s}"] for s in plan["protocol"]["seeds"]},
            )
    trial, curve = restore(
        state, spec["seed"], device, sha(root / "plan.json"), locked(plan)
    )
    assert trial.hashes() == spec["hashes"]
    inputs = torch.load(state / "replay.pt", map_location="cpu", weights_only=True)
    actual = witness(trial, inputs)
    with np.load(state / "witness.npz", allow_pickle=False) as expected:
        assert set(actual) == set(expected.files)
        assert all(np.array_equal(v, expected[k]) for k, v in actual.items())
    if not spec["pilot"]:
        from .charts import raw_log, COLUMNS, summarize

        raw = raw_log(trial)
        with np.load(state / "training.npz", allow_pickle=False) as data:
            assert data["weights"].tolist() == list(trial.weights)
            assert data["columns"].tolist() == COLUMNS and np.array_equal(
                raw, data["data"]
            )
        assert read(state / "curves.json") == summarize(trial, curve, raw)
    if spec["pilot"]:
        assert extra_update(trial, inputs) == spec["next"]
    print(
        "Clean restore verified all arms, AdamW, anchor, grid, bytes, projection and aligned delta",
        flush=True,
    )


if __name__ == "__main__":
    main()
