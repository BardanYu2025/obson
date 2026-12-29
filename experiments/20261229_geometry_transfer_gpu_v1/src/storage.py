"""Sealed per-stage recovery. A receipt binds inputs, arm and file identity."""

import numpy as np
from .identity import atomic, save, check, read, stamp, sha


def write_arrays(path, values):
    with atomic(path) as tmp:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **values)


def materialize(path, plan, make):
    receipt = path.with_suffix(".receipt.json")
    tag = dict(plan=plan, arm=path.parent.name, stage=path.name)
    if receipt.exists():
        old = read(receipt)
        if old["identity"] != tag:
            raise ValueError("wrong run or swapped stage")
        check(path, old["file"])
        print("Verified cached stage", path, flush=True)
    else:
        write_arrays(path, make())
        save(receipt, dict(identity=tag, file=stamp(path)))
    return read(receipt)["file"]


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def locked(work, contract):
    p = work / "plan.json"
    check(p, read(work / "plan-receipt.json"))
    obj = read(p)
    if obj["contract"] != contract:
        raise ValueError("Hardware, software, parents, data or design changed")
    return obj, sha(p)
