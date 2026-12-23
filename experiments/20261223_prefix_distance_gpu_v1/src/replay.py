import numpy as np
import torch

from .delivery import audit_recovery, compare
from .identity import ROOT, check, read, release, revision, digest
from .inference import read as decode
from .inference import restore
from .prefix import verify_isolated
from .runtime import setup


def main():
    for k, v in read(ROOT / "manifest.json").items():
        check(ROOT / k, v)
    plan = read(ROOT / "plan.json")
    if release() != plan["source"]["release"] or revision() != plan["source"]["commit"]:
        raise RuntimeError("Code mismatch")
    if plan["synthetic"]:
        device = torch.device("cpu")
        torch.set_num_threads(1)
    else:
        device, source = setup()
        if source != plan["source"]:
            raise RuntimeError("Unmatched runtime")
    case = torch.load(ROOT / "fixture.pt", weights_only=True, map_location="cpu")
    expected = case["expected"]
    actual = audit_recovery(ROOT, plan, case["x"], expected["pilot"], device)
    compare(expected, actual)
    if not expected["pilot"]:
        check(ROOT / "matrix.json", read(ROOT / "matrix-receipt.json"))
        matrix = read(ROOT / "matrix.json")
        assert dict(matrix, arm=plan["arm"]) == plan
        for archive in sorted(ROOT.glob("snapshot-*.pt")):
            receipt = read(archive.with_suffix(".json"))
            check(archive, receipt)
            state = torch.load(archive, map_location="cpu", weights_only=True)
            if not (
                state["identity"] == receipt["identity"] == digest(plan)
                and state["seed"]
                == receipt["seed"]
                == read(ROOT / "latest.json")["seed"]
                and state["step"] == receipt["step"]
                and state["architecture"] == plan["architecture"]
                and all(
                    int(v["step"]) == state["step"]
                    for v in state["optimizer"]["state"].values()
                )
            ):
                raise ValueError("snapshot mismatch")
            del state
        net, unit = restore(ROOT / read(ROOT / "latest.json")["name"], device)
        verify_isolated(net, unit, device, ROOT / "isolated.npz")
        # Reprice exported states alone. No re-encoding of the OHLC examples.
        with np.load(ROOT / "examples.npz", allow_pickle=False) as examples:
            for key in examples.files:
                if not key.endswith("-z"):
                    continue
                name = key[:-2]
                price, length = decode(
                    net, torch.tensor(examples[key], device=device), unit
                )
                truth = torch.from_numpy(examples[name + "-quote"])
                torch.testing.assert_close(
                    length.cpu(),
                    torch.from_numpy(examples[name + "-length"]),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    price[:, : truth.shape[1]].flip(1).cpu(),
                    truth,
                    atol=1e-7,
                    rtol=1e-7,
                    equal_nan=True,
                )
    print(
        "Clean restore verified state, lengths, OHLC and AdamW. Next update checked:",
        expected["pilot"],
    )


if __name__ == "__main__":
    main()
