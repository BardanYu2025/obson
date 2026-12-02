"""Clean-process replay of the two preflight checkpoints from the exported bundle."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .assets import load_checkpoint, release_id
from .common import digest, identity, read_json
from .objective import optimizer
from .run import device_setup, new_model, ready_data
from .views import sample


def tensor_hash(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


@torch.no_grad()
def replay(cache, run):
    receipt = read_json(run / "preflight.json")
    if (
        release_id(published=False)["release_sha256"]
        != receipt["release"]["release_sha256"]
    ):
        raise ValueError("Restored release differs from preflight")
    if digest(cache / "scales.json") != receipt["scales"]:
        raise ValueError("Restored reference uses different source scales")
    device = device_setup()
    corpus, stats = ready_data(cache)
    report = {}
    for arm in ("P2", "P3"):
        ref = receipt["arms"][arm]["replay_reference"]
        s = sample(corpus.shard(ref["source"]), ref["row"], stats)
        model = new_model(arm, stats, 42, device)
        opt = optimizer(model)
        rid = identity([receipt["release"], receipt["scales"], arm, "preflight"])
        step, trace = load_checkpoint(run / arm, "last", model, opt, rid)
        z = model.encode(s)
        pred = model.read(
            z, s.query, s.period, s.current, s.block, s.slot, np.asarray(ref["indices"])
        )[0]
        if (
            step != 1
            or len(trace) != 1
            or not opt.state
            or tensor_hash(z) != ref["state_sha256"]
            or tensor_hash(pred) != ref["readout_sha256"]
        ):
            raise ValueError(f"Fresh-process checkpoint replay differs for {arm}")
        report[arm] = {
            "step": step,
            "optimizer_states": len(opt.state),
            "state_sha256": tensor_hash(z),
            "readout_sha256": tensor_hash(pred),
        }
        del model, opt
    return report


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1]), Path(sys.argv[2]))))
