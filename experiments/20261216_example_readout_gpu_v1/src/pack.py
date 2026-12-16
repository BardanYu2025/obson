"""Portable serving artifacts. Verify before restoring our own trusted outputs."""

import io
import json
import tarfile
import shutil
from pathlib import Path
import torch
from .identity import atomic, check, sha, read


def write_state(path, state):
    # Some torch builds reject an ASCII path ending in a hidden temporary
    # filename. Pass a binary stream and close it before the atomic rename.
    with atomic(path) as tmp:
        with tmp.open("wb") as stream:
            torch.save(state, stream)


def pack(path, files):
    members = {k: dict(bytes=f.stat().st_size, sha256=sha(f)) for k, f in files.items()}
    with atomic(path) as tmp, tarfile.open(tmp, "w:gz", compresslevel=1) as t:
        for k, f in files.items():
            if f.is_symlink() or not f.is_file():
                raise ValueError("Invalid asset")
            t.add(f, arcname=k, recursive=False)
        z = json.dumps(members, sort_keys=True).encode()
        info = tarfile.TarInfo("members.json")
        info.size = len(z)
        t.addfile(info, io.BytesIO(z))
    return dict(
        name=path.name, bytes=path.stat().st_size, sha256=sha(path), members=members
    )


def unpack(path, receipt, dest):
    check(path, receipt)
    remaining = set(receipt["members"]) | {"members.json"}
    with tarfile.open(path, "r:gz") as tar:
        for m in tar:
            k = m.name
            if (
                not m.isfile()
                or k not in remaining
                or Path(k).is_absolute()
                or ".." in Path(k).parts
                or k != str(Path(k))
            ):
                raise ValueError("Bad member")
            remaining.remove(k)
            f = dest / k
            f.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as s, f.open("xb") as t:
                shutil.copyfileobj(s, t)
            if k != "members.json":
                check(f, receipt["members"][k])
    if remaining or read(dest / "members.json") != receipt["members"]:
        raise ValueError("Bad inventory")
