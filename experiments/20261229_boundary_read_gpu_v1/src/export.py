"""Archive independent readers with SHA-bound external parents. Verify in an empty process."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .batch import certified
from .delivery import package, unpack
from .identity import CFG, ROOT, check, read, save, sha
from .runtime import setup
from .train import replay
from .verify import WORK


def clean(code, folder):
    subprocess.run(
        [sys.executable, "-B", "-m", "src.export", str(folder)],
        cwd=code,
        check=True,
        env={**os.environ, "PYTHONPATH": ""},
    )


def verify_state(folder, dev):
    done = read(folder / "done.json")
    certified(folder, done["identity"])
    who = replay(folder / "state.pt", dev)
    assert who == done["identity"]
    return who


def export(arm):
    path = WORK / "formal" / arm
    dest = WORK / "download" / f"boundary-v1-{arm}.tar.gz"
    receipt = path / "restored.json"
    if receipt.is_file():
        obj = read(receipt)
        check(dest, obj["ticket"])
        assert obj["plan"] == sha(WORK / "plan.json")
        assert read(dest.with_name(dest.name + ".json")) == obj["ticket"]
        return obj
    keys = [
        *read(ROOT / "release.json")["files"],
        "release.json",
        "delivery-ticks.json",
        "publication.json",
    ]
    items = {"code/" + k: ROOT / k for k in keys}
    items.update(
        {k: WORK / k for k in ["verified.json", "plan.json", "plan-receipt.json"]}
    )
    for p in path.rglob("*"):
        if (
            p.is_file()
            and p.suffix in (".pt", ".json", ".npz", ".csv")
            and p.name != "restored.json"
        ):
            items["formal/" + str(p.relative_to(path))] = p
    print("Export and replay", arm, len(items), flush=True)
    ticket = package(dest, items)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        tmp = Path(tmp)
        unpack(dest, ticket, tmp)
        for k, p in items.items():
            assert sha(tmp / k) == sha(p)
        clean(tmp / "code", tmp / "formal")
    result = dict(ticket=ticket, plan=sha(WORK / "plan.json"), states=56, clean=True)
    save(receipt, result)
    return result


def finish(results):
    assert set(results) == set(CFG["arms"])
    keys = ("read", "representation")
    passed = {
        k: all(
            r["decision"][group][k]
            for r in results.values()
            for group in ("seen", "held")
        )
        for k in keys
    }
    status = dict(
        passed=passed,
        independent_gain=all(passed.values()),
        results=results,
        promotion=False,
        holdout_open=False,
    )
    save(WORK / "summary.json", status)
    items = {
        k: WORK / k
        for k in ("plan.json", "plan-receipt.json", "verified.json", "summary.json")
    }
    for arm in CFG["arms"]:
        folder = WORK / "formal" / arm
        for p in folder.rglob("*"):
            if (
                p.suffix in (".csv", ".json")
                or p.name in ("rows.npz", "panel.npz")
                or (p.name == "scores.npz" and p.parent.parent.name == "trained")
            ):
                items[str(p.relative_to(WORK))] = p
    ticket = package(WORK / "download/boundary-v1-review.tar.gz", items)
    save(
        WORK / "complete.json",
        dict(
            review=ticket,
            passed=passed,
            exports={k: r["export"] for k, r in results.items()},
        ),
    )
    print("Completed. Review:", ticket, "Mechanism only:", passed, flush=True)


if __name__ == "__main__":
    dev, identity = setup()
    folder = Path(sys.argv[1])
    if (folder / "pilot.pt").is_file():
        assert replay(folder / "pilot.pt", dev)["pilot"]
        print("Pilot restored in a clean process", flush=True)
    else:
        check(folder.parent / "plan.json", read(folder.parent / "plan-receipt.json"))
        assert read(folder.parent / "plan.json")["runtime"] == identity
        paths = sorted(folder.glob("*/*/done.json"))
        assert len(paths) == 56
        for p in paths:
            who = verify_state(p.parent, dev)
            assert who["plan"] == sha(folder.parent / "plan.json")
            assert (
                who["job"] == p.parent.name
                and who["representation"] == p.parent.parent.name
            )
        print("56 paired readers, AdamW and witness updates replayed", flush=True)
