"""Read-only parent validation, including in no-card mode. No pickle loading here."""

import hashlib
import json
import os
import tarfile
from pathlib import Path

from .identity import CFG, ROOT, check, offline_ticks, read, release, revision, sha

PARENTS = read(ROOT / "configs/parents.json")
BASE = Path(
    os.environ.get("BABEL_PARENT", "/root/autodl-tmp/babel-write-start-v2")
).resolve()
INPUT = BASE / "inputs"


def archive(arm):
    return BASE / "download" / PARENTS["arms"][arm]["export"]["name"]


def signature(b):
    return dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())


def contents(arm, load_native=False):
    spec = PARENTS["arms"][arm]
    path = archive(arm)
    check(path, spec["export"])
    keys = {
        "proof.pt",
        "public.pt",
        "start.pt",
        "latest.json",
        "plan.json",
        "plan-receipt.json",
        "code/release.json",
        "code/publication.json",
    }
    if load_native:
        keys.update(f"scores/native-{k}.npz" for k in CFG["periods"])
    seen = set()
    got = {}
    with tarfile.open(path, "r|gz") as f:
        for info in f:
            name = info.name
            if (
                not info.isfile()
                or name in seen
                or ".." in Path(name).parts
                or Path(name).is_absolute()
            ):
                raise ValueError(name)
            seen.add(name)
            if name in keys:
                got[name] = f.extractfile(info).read()
    if (
        got.keys() != keys
        or len(seen) != spec["export"]["members"]
        or "step-17661.pt" not in seen
    ):
        raise ValueError("Missing or duplicate member")
    pub = json.loads(got["code/publication.json"])
    assert pub == {k: PARENTS[k] for k in ("commit", "release")}
    assert signature(got["code/release.json"])["sha256"] == PARENTS["release"]
    assert json.loads(got["code/release.json"])["files"]["src/model.py"] == sha(
        ROOT / "src/model.py"
    )
    assert json.loads(got["latest.json"])["step"] == CFG["steps"]
    assert signature(got["start.pt"]) == spec["start"]
    assert (
        signature(got["plan.json"])
        == json.loads(got["plan-receipt.json"])
        == PARENTS["plan"]
    )
    plan = json.loads(got["plan.json"])
    assert plan["orders"] == PARENTS["orders"] and plan["steps"] == CFG["steps"]
    assert plan["starts"][arm[:3]]["init"][arm[-1]] == spec["init"]
    if load_native:
        for k, h in spec["native"].items():
            assert signature(got[f"scores/native-{k}.npz"]) == h
    print("Verified", arm, CFG["steps"], path, spec["export"]["sha256"], flush=True)
    return got


def inputs():
    for name, ref in read(ROOT / "configs/tape.json")["files"].items():
        check(INPUT / name, ref)
    check(ROOT / "replay8.npz", read(ROOT / "configs/binding.json")["old8"])
    if not offline_ticks():
        raise ValueError("Use the offline package with its bound tick table")


def main():
    print("Verified code", release(), revision())
    for arm in CFG["arms"]:
        contents(arm, True)
    inputs()
    print(
        "Two immutable exports and market inputs verified. No GPU needed. No model executed."
    )


if __name__ == "__main__":
    main()
