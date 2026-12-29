"""AutoDL Linux. Dry run by default. Share only identical staged, immutable inputs."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import stat
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
SOURCE = "babel-cross-path-v1"
OTHER = (
    "babel-write-start-v1",
    "babel-write-start-v2",
    "babel-price-geometry-v1",
    "babel-boundary-read-v1",
)
PINS = {
    "bars.i8": "fc432b727d0d132435ba3b60b73b180221ba3073736c05c30d2ed1b056e4a8f9",
    "runs.json": "c67ac5d00011aa6ae271bc151878567d359dead7cb0327fd04e0c28e2b6c888e",
    "write-start-873-A.tar.gz": "de6bfe9b671d578d87a4119d94b8c3f70bdb45398cffeb785043e41295cf2d34",
    "write-start-874-A.tar.gz": "4a293da35cec3f04d56a255344e35c13e93a963705bed74d829f2f1edf06425d",
}
GIB = 2**30


def snap(p):
    if p.resolve(strict=True) != p:
        raise ValueError(f"跳过链接 {p}")
    s = p.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_dev != ROOT.stat().st_dev:
        raise ValueError(f"非普通文件或跨盘 {p}")
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_uid, s.st_gid, s.st_mode)


def verify(p, h):
    token = snap(p)
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != h or snap(p) != token:
        raise ValueError(f"内容不匹配或正在变化 {p}")
    return token


def plan():
    jobs = []
    for name, h in PINS.items():
        origin = ROOT / SOURCE / "inputs" / name
        a = verify(origin, h)
        for group in OTHER:
            if name.endswith(".tar.gz") and group != "babel-boundary-read-v1":
                continue
            p = ROOT / group / "inputs" / name
            try:
                b = snap(p)
                if b[:2] == a[:2] or p.stat().st_nlink != 1:
                    print("已共享或多链接，保留", p)
                    continue
                if b[2] != a[2] or b[4:] != a[4:] or verify(p, h) != b:
                    print("大小、权限或身份不同，保留", p)
                    continue
            except (OSError, ValueError) as e:
                print("保留", p, e)
                continue
            size = p.stat().st_blocks * 512
            print(f"完全相同 {size / GIB:.3f} GiB  {p}", flush=True)
            jobs.append((origin, a, p, b, size))
    return jobs


def install(job):
    source, a, dest, b, _ = job
    tmp = dest.with_name(".babel-link-" + uuid.uuid4().hex)
    if snap(source) != a or snap(dest) != b or dest.stat().st_nlink != 1:
        raise RuntimeError("核验后发生变动，已中止")
    os.link(source, tmp, follow_symlinks=False)
    try:
        if snap(tmp) != a or snap(dest) != b or dest.stat().st_nlink != 1:
            raise RuntimeError("提交前发生变动，已中止")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    if not os.path.samefile(source, dest) or verify(dest, PINS[dest.name]) != a:
        raise RuntimeError("替换后复核异常，请停止写入")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    apply = parser.parse_args().apply
    if ROOT.resolve() != ROOT:
        raise RuntimeError("数据盘路径异常")
    with ExitStack() as stack:
        for folder in (SOURCE, *OTHER):
            lock_name = (
                ".lock"
                if folder in (SOURCE, "babel-boundary-read-v1")
                else "owner.lock"
            )
            lock = ROOT / folder / lock_name
            if lock.is_file():
                snap(lock)
                f = stack.enter_context(lock.open("rb"))
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = shutil.disk_usage(ROOT).free
        jobs = plan()
        delta = sum(j[-1] for j in jobs)
        print(
            f"预计可释放 {delta / GIB:.2f} GiB，完成后约 {(start + delta) / GIB:.2f} GiB"
        )
        if not apply:
            print("仅核对，没有修改。确认这些实验均未运行后，使用 --apply 执行。")
            return
        if start >= 17 * GIB or not jobs:
            print("空间已足或没有可共享副本，无操作")
            return
        if start + delta < 16 * GIB:
            raise SystemExit("去重后仍不足 16 GiB，本次无操作。")
        journal = ROOT / f"babel-cache-links-{time.time_ns()}.jsonl"
        print("变更日志", journal, flush=True)
        with journal.open("x") as f:
            for job in jobs:
                source, a, dest, b, size = job
                for state in ("before", "after"):
                    if state == "after":
                        install(job)
                    print(
                        json.dumps(
                            dict(
                                state=state,
                                path=str(dest),
                                source=str(source),
                                previous_inode=b[1],
                                canonical_inode=a[1],
                                sha256=PINS[dest.name],
                                bytes=size,
                            )
                        ),
                        file=f,
                        flush=True,
                    )
                    os.fsync(f.fileno())
        end = shutil.disk_usage(ROOT).free
        print(
            f"实际增加 {(end - start) / GIB:.2f} GiB，现可用 {end / GIB:.2f} GiB。保留全部路径，勿原地改写共享文件。"
        )


if __name__ == "__main__":
    main()
