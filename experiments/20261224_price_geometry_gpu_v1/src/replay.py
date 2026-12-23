import sys
from pathlib import Path
from types import SimpleNamespace
from .storage import load, restore, replay_file
from .identity import check
from .runtime import setup
from .train import initialize, fingerprint, update


def replay(file, proof, device):
    p = load(proof)
    check(file, p["file"])
    obj = load(file)
    net, opt = initialize(p["seed"], device)
    step = restore(net, opt, obj, p["seed"], obj["key"])

    def compare(tail):
        assert fingerprint(net) == p["weights" if not tail else "after"]
        assert (
            fingerprint({k: o.state_dict() for k, o in opt.items()}) == p["adam" + tail]
        )

    compare("")
    replay_file(net, p, device)
    if "rows" in p:
        data = SimpleNamespace(scale=p["scale"].numpy(), tape=p["tape"].numpy())
        update(net, opt, data, p["rows"].numpy(), p["budget"], step + 1)
        compare("_after")
    print(
        "Clean replay verified parameters, AdamW, independent FP32 prices",
        "and next update" if "rows" in p else "",
        flush=True,
    )


if __name__ == "__main__":
    dev, _ = setup()
    replay(Path(sys.argv[1]), Path(sys.argv[2]), dev)
