"""Local packer. Use only a pushed release and a static price-tick table of the sealed identity."""

import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if len(sys.argv) != 4:
        raise SystemExit("offline.py TABLE REPLAY8 DESTINATION")
    table = Path(sys.argv[1]).read_bytes()
    output = Path(sys.argv[3])
    commit = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    git("merge-base", "--is-ancestor", commit, "origin/codex/babel-next")
    prefix = git("rev-parse", "--show-prefix").decode().strip()
    if prefix != "experiments/" + ROOT.name + "/":
        raise ValueError("wrong root")

    def get(key):
        return git("show", commit + ":" + prefix + key)

    release = get("release.json")
    files = {"release.json": release}
    for key, h in json.loads(release)["files"].items():
        if Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError(key)
        data = get(key)
        if sha(data) != h:
            raise ValueError(key)
        files[key] = data
    if sha(table) != json.loads(files["configs/binding.json"])["table_sha"]:
        raise ValueError("table")
    files["delivery-ticks.json"] = table
    old = Path(sys.argv[2]).read_bytes()
    if (
        dict(bytes=len(old), sha256=sha(old))
        != json.loads(files["configs/binding.json"])["old8"]
    ):
        raise ValueError("reference scores")
    files["replay8.npz"] = old
    files["publication.json"] = json.dumps(
        dict(commit=commit, release=sha(release)), sort_keys=True
    ).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        p = Path(tmp) / "archive"
        with (
            p.open("wb") as fh,
            gzip.GzipFile(filename="", fileobj=fh, mode="wb", mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w") as tar,
        ):
            for key, data in sorted(files.items()):
                entry = tarfile.TarInfo(ROOT.name + "/" + key)
                entry.size = len(data)
                entry.mode = 0o644
                tar.addfile(entry, io.BytesIO(data))
        with tarfile.open(p, "r:gz") as tar:
            for key, data in files.items():
                if tar.extractfile(ROOT.name + "/" + key).read() != data:
                    raise ValueError("package")
        os.link(p, output)
    print(commit, sha(release), sha(output.read_bytes()), output)


if __name__ == "__main__":
    main()
