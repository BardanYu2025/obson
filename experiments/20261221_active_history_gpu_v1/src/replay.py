"""Only launched inside the freshly extracted experiment."""

import sys
from pathlib import Path

import torch

from .delivery import restore
from .guards import witness
from .identity import CFG, check, read, release, sha
from .runtime import device_setup


def main():
    root = Path(sys.argv[1])
    for k, v in read(root / "manifest.json").items():
        check(root / k, v)
    check(root / "plan.json", read(root / "plan-receipt.json"))
    plan = read(root / "plan.json")
    check(root / "addresses.npz", plan["addresses"])
    assert release() == plan["source"]["release"] and CFG == plan["protocol"]
    if sys.argv[2:] == ["synthetic"]:
        assert plan["synthetic"]
        device = torch.device("cpu")
        torch.set_num_threads(1)
    else:
        assert not plan["synthetic"] and not sys.argv[2:]
        device = device_setup()
    state = root / "state"

    def load(k):
        return torch.load(state / k, weights_only=True, map_location="cpu")

    sample = load("sample.pt")
    parent = load("parent-A.pt")
    assert sample["seed"] == parent["seed"]
    assert plan["frozen"][str(parent["seed"])] == parent["digest"]
    m = restore(state, parent, device, sha(root / "plan.json"))
    x, mask = sample["x"].to(device), sample["mask"].to(device)
    got = witness(m, x, mask)
    assert set(got) == set(sample["expected"])
    for k, z in got.items():
        assert torch.equal(z, sample["expected"][k]), k
    if sample["pilot"]:
        m.advance(x, mask)
        assert m.hashes() == sample["next"]
    else:
        r = read(state / "metrics.json")
        assert (
            m.step == CFG["steps"]
            and r["hashes"] == m.hashes()
            and read(state / "curve.json") == m.curve
        )
    print(
        "Clean restore OK. A, AdamW, addresses, masked answers, record and delta.",
        flush=True,
    )


if __name__ == "__main__":
    main()
