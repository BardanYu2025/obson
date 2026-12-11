#!/usr/bin/env python3
"""Compact identical legacy cache arrays and verified preflight extracts on AutoDL.

Only the three named legacy work directories are eligible. Model run directories,
raw data, environments, and complete archives retain their paths and contents.
"""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile
import time
import uuid


WORK_NAMES = ("babel_state_v4", "babel_state_v5", "babel_state_v6")
ARRAY_PATH = re.compile(r"s[0-9]{4}/(?:time|flags|trade_day|segment|1|5|15|60)\.npy\Z")
PREFLIGHT_NAME = re.compile(r"preflight-[0-9a-f]{12}\Z")


def signature(path):
    info = path.lstat()
    if path.resolve() != path or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file without symlinks: {path}")
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        stat.S_IMODE(info.st_mode),
        info.st_uid,
        info.st_gid,
    )


def digest(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        result.update(chunk)
    return result.hexdigest()


def checked_digest(path, expected=None):
    before = signature(path)
    with path.open("rb") as stream:
        result = digest(stream)
    if signature(path) != before or (expected is not None and result != expected):
        raise ValueError(f"Changed file or checksum mismatch: {path}")
    return result, before


def lock(stack, path):
    if path.is_symlink():
        raise ValueError(f"Symlink lock: {path}")
    stream = stack.enter_context(path.open("a"))
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def compact_arrays(workdirs, apply, record):
    canonical = {}
    replaced = checked = released = 0
    for work in workdirs:
        catalogue_path = work / "catalogue.json"
        signature(catalogue_path)
        catalogue = json.loads(catalogue_path.read_text())
        for relative, expected in sorted(catalogue["files"].items()):
            if not ARRAY_PATH.fullmatch(relative):
                continue
            path = work / relative
            actual, before = checked_digest(path, expected)
            checked += 1
            # Equal contents, filesystem and access permissions are required.
            key = (actual, before[0], before[2], *before[4:])
            if key not in canonical:
                canonical[key] = (path, before)
                continue
            source, source_before = canonical[key]
            if before[:2] == source_before[:2]:
                continue
            if signature(source) != source_before or signature(path) != before:
                raise ValueError("Cache changed during comparison")
            info = path.stat()
            estimate = info.st_blocks * 512 if info.st_nlink == 1 else 0
            if apply:
                temporary = path.with_name(".babel-link-" + uuid.uuid4().hex)
                try:
                    os.link(source, temporary)
                    if signature(path) != before or signature(source) != source_before:
                        raise ValueError("Cache changed before replacement")
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
                if path.stat().st_ino != source.stat().st_ino:
                    raise ValueError("Hard-link replacement failed")
            record(
                {
                    "action": "shared_cache_array",
                    "applied": apply,
                    "path": str(path),
                    "retained_source": str(source),
                    "sha256": actual,
                    "estimated_bytes_released": estimate,
                }
            )
            released += estimate
            replaced += 1
            if replaced % 500 == 0:
                print(
                    f"已核验 {checked} 个数组，处理 {replaced} 个相同副本", flush=True
                )
    return {
        "checked_arrays": checked,
        "identical_copies": replaced,
        "estimated_bytes_released": released,
    }


def inspect_archive(path):
    receipt_path = Path(str(path) + ".json")
    signature(receipt_path)
    receipt = json.loads(receipt_path.read_text())
    outer, before = checked_digest(path, receipt["sha256"])
    if receipt["bytes"] != before[2] or receipt["name"] != path.name:
        raise ValueError("Archive receipt identity mismatch")
    observed = {}
    manifest = None
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = Path(member.name)
            if (
                not member.isfile()
                or name.is_absolute()
                or ".." in name.parts
                or name.as_posix() != member.name
            ):
                raise ValueError("Unsupported archive member")
            stream = archive.extractfile(member)
            if member.name == "manifest.json":
                if manifest is not None or member.size > 16 * (1 << 20):
                    raise ValueError("Invalid archive manifest")
                manifest = json.loads(stream.read())
                continue
            if member.name in observed:
                raise ValueError("Duplicate archive member")
            observed[member.name] = {"bytes": member.size, "sha256": digest(stream)}
    if not observed or manifest != observed or signature(path) != before:
        raise ValueError("Archive contents do not match its manifest")
    return (
        outer,
        before,
        {name[4:]: v for name, v in observed.items() if name.startswith("run/")},
    )


def inspect_tree(folder):
    if folder.resolve() != folder or not folder.is_dir():
        raise ValueError("Expected a real preflight directory")
    files, stamps = {}, {}
    released = 0
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlink in preflight directory")
        if path.is_dir():
            continue
        checksum, stamp = checked_digest(path)
        relative = path.relative_to(folder).as_posix()
        files[relative] = {"bytes": stamp[2], "sha256": checksum}
        stamps[path] = stamp
        info = path.stat()
        released += info.st_blocks * 512 if info.st_nlink == 1 else 0
    run = json.loads((folder / "run.json").read_text())
    if run.get("stage") != "preflight":
        raise ValueError("Directory is not labelled as a preflight")
    return files, stamps, released


def compact_preflights(root, workdirs, apply, record):
    removed = released = 0
    for work in workdirs:
        for folder in sorted((work / "preflights").glob("preflight-*")):
            if not PREFLIGHT_NAME.fullmatch(folder.name):
                continue
            try:
                files, stamps, size = inspect_tree(folder)
            except (OSError, ValueError) as error:
                print(f"保留 {folder}，核验失败 {error}", flush=True)
                continue
            verified = None
            for archive in sorted((root / "download").glob(folder.name + "-*.tar.gz")):
                try:
                    checksum, stamp, archived = inspect_archive(archive)
                    if archived != files:
                        raise ValueError("Expanded preflight differs from archive")
                    verified = (archive, checksum, stamp)
                    break
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    EOFError,
                    tarfile.TarError,
                ) as error:
                    print(f"跳过未通过核验的包 {archive.name}，{error}", flush=True)
            if verified is None:
                print(f"保留 {folder}，缺少内容完全匹配的完整包", flush=True)
                continue
            archive, checksum, archive_stamp = verified
            if apply:
                current = {p for p in folder.rglob("*") if not p.is_dir()}
                if (
                    current != set(stamps)
                    or signature(archive) != archive_stamp
                    or any(signature(p) != old for p, old in stamps.items())
                ):
                    raise ValueError("Preflight changed after verification")
                shutil.rmtree(folder)
            record(
                {
                    "action": "archived_preflight_extract",
                    "applied": apply,
                    "removed_directory": str(folder),
                    "retained_archive": str(archive),
                    "archive_sha256": checksum,
                    "files_verified": len(files),
                    "estimated_bytes_released": size,
                }
            )
            removed += 1
            released += size
            print(
                f"{'已清理' if apply else '可清理'}旧预检展开副本 {folder.name}，完整包已核验并保留",
                flush=True,
            )
    return {"verified_extracts": removed, "estimated_bytes_released": released}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    workdirs = [root / name for name in WORK_NAMES if (root / name).exists()]
    if any(p.resolve() != p or not p.is_dir() for p in workdirs):
        raise ValueError("Legacy work directory is a link or not a directory")
    before = shutil.disk_usage(root).free
    with ExitStack() as stack:
        lock(stack, root / ".babel-space-reclaim.lock")
        for work in workdirs:
            lock(stack, work / ".prepare.lock")
            lock(stack, work / ".preflight.lock")
        log_path = root / f"babel-space-reclaim-{time.time_ns()}.jsonl"
        log = stack.enter_context(log_path.open("x"))

        def record(row):
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()

        print("开始逐文件校验旧行情缓存与预检包", flush=True)
        record(
            {"kind": "start", "apply": args.apply, "workdirs": list(map(str, workdirs))}
        )
        arrays = compact_arrays(workdirs, args.apply, record)
        preflights = compact_preflights(root, workdirs, args.apply, record)
        after = shutil.disk_usage(root).free
        record(
            {
                "kind": "complete",
                "arrays": arrays,
                "preflights": preflights,
                "free_before": before,
                "free_after": after,
            }
        )
    print(
        f"可用空间 {after / 2**30:.2f} GiB，实际增加 {(after - before) / 2**30:.2f} GiB",
        flush=True,
    )
    print(f"操作记录 {log_path}", flush=True)


if __name__ == "__main__":
    main()
