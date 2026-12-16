"""Closed, read-back verified diagnostic report. Originals stay outside the work directory."""

import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from .diagnose import keys, paths, receipt, replay
from .identity import CFG, ROOT, SOURCE, atomic, check, read, save, sha


def files(work):
    paths_out = [work / n for n in ("plan.json", "plan-receipt.json", "decision.json")]
    for key in keys():
        paths_out.extend(paths(work, key))
    return {p.relative_to(work).as_posix(): p for p in paths_out}


def archive(path, members):
    manifest = {k: receipt(v) for k, v in members.items()}
    with atomic(path) as tmp, tarfile.open(tmp, "w:gz", compresslevel=1) as tf:
        for name, p in members.items():
            if p.is_symlink() or not p.is_file():
                raise ValueError("bad report file")
            tf.add(p, arcname=name, recursive=False)
        data = json.dumps(manifest, sort_keys=True).encode()
        entry = tarfile.TarInfo("members.json")
        entry.size = len(data)
        tf.addfile(entry, io.BytesIO(data))
    return dict(name=path.name, **receipt(path), members=manifest)


def unpack(path, token, dest):
    check(path, token)
    expected = set(token["members"]) | {"members.json"}
    with tarfile.open(path, "r:gz") as tf:
        for ent in tf:
            k = ent.name
            if (
                not ent.isfile()
                or k not in expected
                or Path(k).is_absolute()
                or ".." in Path(k).parts
                or str(Path(k)) != k
            ):
                raise ValueError("unsafe report member")
            expected.remove(k)
            p = dest / k
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as out:
                out.write(tf.extractfile(ent).read())
            if k != "members.json":
                check(p, token["members"][k])
    if expected or read(dest / "members.json") != token["members"]:
        raise ValueError("missing report file")


def verify_extracted(directory):
    from .identity import release
    from .parents import checked_archive

    if (
        ROOT != directory / "experiment"
        or read(directory / "plan.json")["source"]["release"] != release()
    ):
        raise ValueError("wrong restored source")
    for seed in CFG["seeds"]:
        checked_archive(directory / "parents", seed)
    if replay(directory) != read(directory / "decision.json"):
        raise ValueError("replay failure")


def deliver(work, folder):
    result = replay(work)
    save(work / "decision.json", result)
    assets = files(work)
    download = work / "download"
    download.mkdir(exist_ok=True)
    for label in ("review", "full"):
        if label == "full":
            for name in [*read(ROOT / "release.json")["files"], "release.json"]:
                assets["experiment/" + name] = ROOT / name
            for spec in SOURCE["archives"].values():
                path = folder / spec["name"]
                check(path, spec)
                assets["parents/" + spec["name"]] = path
        path = download / f"order-{label}.tar.gz"
        token = archive(path, assets)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            root = Path(tmp).resolve()
            unpack(path, token, root)
            if replay(root) != result:
                raise ValueError("replayed scores changed")
            if label == "full":
                env = dict(os.environ)
                env.pop("PYTHONPATH", None)
                subprocess.run(
                    [sys.executable, "-B", "-m", "src.export", str(root)],
                    cwd=root / "experiment",
                    env=env,
                    check=True,
                )
        save(Path(str(path) + ".json"), token)
    save(
        work / "complete.json",
        dict(
            plan=sha(work / "plan.json"),
            decision=sha(work / "decision.json"),
            downloads={p.name: receipt(p) for p in download.glob("order-*.tar.gz*")},
        ),
    )
    return completed(work)


def completed(work):
    report = read(work / "complete.json")
    if (
        sha(work / "plan.json") != report["plan"]
        or sha(work / "decision.json") != report["decision"]
        or replay(work) != read(work / "decision.json")
    ):
        raise ValueError("changed completed run")
    for label in ("full", "review"):
        for ext in ("tar.gz", "tar.gz.json"):
            name = "order-" + label + "." + ext
            check(work / "download" / name, report["downloads"][name])
    print(
        "Complete. No network updates. Decision:",
        read(work / "decision.json")["primary"],
    )
    print("Review:", work / "download/order-review.tar.gz")
    print("Full backup:", work / "download/order-full.tar.gz")


if __name__ == "__main__":
    verify_extracted(Path(sys.argv[1]).resolve())
