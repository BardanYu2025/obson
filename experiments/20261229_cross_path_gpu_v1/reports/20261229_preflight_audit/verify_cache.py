import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

base = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("dedup", base / "babel-cache-dedup.py")
z = importlib.util.module_from_spec(s)
s.loader.exec_module(z)
x = base.parents[1]
expected = json.loads((x / "configs/tape.json").read_text())["files"]
for i, j in json.loads((x / "configs/parents.json").read_text())["arms"].items():
    if i.endswith("-A"):
        expected[j["export"]["name"]] = j["export"]
assert z.PINS == {n: k["sha256"] for n, k in expected.items()}
print(
    sum((4 if not k.endswith("gz") else 1) * v["bytes"] for k, v in expected.items())
    / 2**30
)
with tempfile.TemporaryDirectory(dir=base) as d:
    z.ROOT = Path(d).resolve()
    z.PINS = {k: hashlib.sha256(k.encode()).hexdigest() for k in z.PINS}
    for g in (z.SOURCE, *z.OTHER):
        loc = z.ROOT / g / "inputs"
        loc.mkdir(parents=True)
        for k in z.PINS:
            (loc / k).write_bytes(k.encode())
        (loc / "final.pt").write_bytes(b"must survive")
    import fcntl

    lock = z.ROOT / z.OTHER[0] / "owner.lock"
    sys.argv = ["verify"]
    with lock.open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            z.main()
            raise AssertionError
        except BlockingIOError:
            pass
    z.main()
    jobs = z.plan()
    assert len(jobs) == 10
    jobs[-1][2].write_bytes(b"wrong")
    try:
        z.install(jobs[-1])
        raise AssertionError
    except RuntimeError:
        pass
    v = jobs[-2][2]
    v.unlink()
    v.symlink_to(jobs[-2][0])
    assert len(z.plan()) == 8
    sys.argv = ["dedup", "--apply"]
    with patch.object(
        z.shutil, "disk_usage", return_value=SimpleNamespace(free=10 * z.GIB)
    ):
        try:
            z.main()
            raise AssertionError("insufficient storage must leave all untouched")
        except SystemExit:
            pass
    assert len(z.plan()) == 8
    with patch.object(
        z.shutil, "disk_usage", return_value=SimpleNamespace(free=16 * z.GIB)
    ):
        z.main()
        z.main()
    logs = list(z.ROOT.glob("babel-cache-links-*.jsonl"))
    assert len(logs) == 1 and len(logs[0].read_text().splitlines()) == 16
    for a, _, b, _, _ in jobs[:-2]:
        assert a.samefile(b)
    assert not z.plan()
    assert all(
        (z.ROOT / g / "inputs" / "final.pt").read_bytes() == b"must survive"
        for g in z.OTHER
    )
print("Verified, changed file and symlink skipped. No real paths modified.")
