import tarfile

from .identity import atomic, save, sha, stamp


def package(out, members):
    if len(members) != len(set(members)) or any(
        p.is_symlink() or not p.is_file() for p in members.values()
    ):
        raise ValueError("invalid export")
    with atomic(out) as tmp:
        with tarfile.open(tmp, "w:gz", compresslevel=2) as arc:
            for k, p in sorted(members.items()):
                arc.add(p, arcname=k, recursive=False)
        import hashlib

        with tarfile.open(tmp, "r|gz") as arc:
            seen = set()
            for item in arc:
                assert item.isfile() and item.name in members and item.name not in seen
                assert hashlib.file_digest(
                    arc.extractfile(item), "sha256"
                ).hexdigest() == sha(members[item.name])
                seen.add(item.name)
            assert seen == set(members)
    receipt = dict(name=out.name, **stamp(out), members=len(members))
    save(out.with_name(out.name + ".json"), receipt)
    return receipt


def unpack(archive, receipt, root):
    """Only signed-by-local-receipt, single-member regular files, fresh empty directory."""
    from pathlib import Path

    from .identity import check

    check(archive, receipt)
    if any(root.iterdir()):
        raise ValueError("nonempty replay destination")
    seen = set()
    with tarfile.open(archive, "r|gz") as tf:
        for item in tf:
            name = Path(item.name)
            if (
                not item.isfile()
                or name.is_absolute()
                or ".." in name.parts
                or name in seen
            ):
                raise ValueError(item.name)
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            import shutil

            with dest.open("xb") as out:
                shutil.copyfileobj(tf.extractfile(item), out)
            seen.add(name)
    if len(seen) != receipt["members"]:
        raise ValueError("incomplete package")
