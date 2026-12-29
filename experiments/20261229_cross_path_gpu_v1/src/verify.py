"""Read-only parent validation, including in no-card mode. No pickle loading here."""

import fcntl
import hashlib
import json
import os
import shutil
import tarfile
from contextlib import contextmanager
from pathlib import Path

from .identity import (
    CFG,
    ROOT,
    atomic,
    check,
    offline_ticks,
    read,
    release,
    revision,
    save,
    sha,
)

PARENTS = read(ROOT / "configs/parents.json")


def archive(arm):
    return WORK / "inputs" / PARENTS["arms"][arm]["export"]["name"]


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
        keys.update(f"scores/native-{k}.npz" for k in (1, 5, 15))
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


ORDER = read(ROOT / "configs/ordered.json")
BASE = Path(
    os.environ.get("BABEL_PARENT", "/root/autodl-tmp/babel-ordered-context-v2")
).resolve()
WORK = Path(
    os.environ.get("BABEL_WORK", "/root/autodl-tmp/babel-cross-path-v1")
).resolve()


@contextmanager
def lock():
    if any(p == WORK or p in WORK.parents or WORK in p.parents for p in (BASE, ROOT)):
        raise ValueError("Keep output separate from source and parents")
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def targets(arm):
    cfg = ORDER["arms"][arm]
    output = WORK / "sealed" / arm
    parent = PARENTS["arms"][arm]["export"]
    items = {"parent/download/" + parent["name"]: (archive(arm), parent)}
    for k, stamp in read(ROOT / "configs/tape.json")["files"].items():
        items["parent/inputs/" + k] = (WORK / "inputs" / k, stamp)
    for name, m in cfg["writers"].items():
        if name not in ("fixed", "trained"):
            continue
        assert m["epoch"] == (1 if name == "fixed" else 384)
        assert m["adam_steps"] == (0 if name == "fixed" else 384)
        items[f"run/long/{name}/" + m["file"]] = (output / (name + ".pt"), m)
    return items


def extract(path, ref, items):
    seen = set()
    with tarfile.open(path, "r|gz") as tf:
        for info in tf:
            key = info.name
            if (
                not info.isfile()
                or key in seen
                or Path(key).is_absolute()
                or ".." in Path(key).parts
            ):
                raise ValueError(key)
            seen.add(key)
            if key in items:
                out, meta = items[key]
                if info.size != meta["bytes"]:
                    raise ValueError(key)
                if not out.exists():
                    with atomic(out) as tmp:
                        with tmp.open("wb") as f:
                            shutil.copyfileobj(tf.extractfile(info), f, length=2**20)
                        check(tmp, meta)
                check(out, meta)
            elif key == "plan.json":
                assert signature(tf.extractfile(info).read()) == ORDER["plan"]
            elif key == "code/publication.json":
                assert json.load(tf.extractfile(info)) == ORDER["publication"]
    if (
        len(seen) != ref["members"]
        or not (set(items) | {"plan.json", "code/publication.json"}) <= seen
    ):
        raise ValueError("incomplete parent archive")


def verified(stage=False):
    if not offline_ticks() or not (ROOT / "publication.json").is_file():
        raise ValueError("Use the released offline package")
    key = dict(
        commit=revision(),
        release=release(),
        archives=[x["archive"] for x in ORDER["arms"].values()],
    )
    receipt = WORK / "verified.json"
    if not stage and (not receipt.is_file() or read(receipt) != key):
        raise ValueError("Run scripts/session.sh verify first")
    for arm in CFG["arms"]:
        ref = ORDER["arms"][arm]["archive"]
        p = BASE / "download" / ref["name"]
        print("Checking", p, flush=True)
        if read(p.with_name(p.name + ".json")) != ref:
            raise ValueError(f"{arm} wrong full package receipt")
        check(p, ref)
        items = targets(arm)
        if stage:
            free = shutil.disk_usage(WORK).free
            if (
                free
                < sum(m["bytes"] for f, m in items.values() if not f.exists()) + 2**30
            ):
                raise OSError("not enough space to stage frozen inputs")
            extract(p, ref, items)
            contents(arm, True)
        for f, m in items.values():
            check(f, m)
        print(
            "Verified",
            arm,
            ref["sha256"],
            "fixed + step-384 trained writer",
            flush=True,
        )
    if stage:
        save(receipt, key)
    return key


if __name__ == "__main__":
    with lock():
        print(verified(True))
        print("Both archives verified. No GPU used, no model executed.")
