"""Check training tape and retain only historical training addresses."""

from pathlib import Path
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HELD = {"AP", "IM", "SR", "au", "eg", "jd", "nr", "sc"}
BLOCK = 28 * 24 * 60


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, message="invariant failed"):
    if not condition:
        raise ValueError(message)


def market(folder):
    for k, info in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        p = folder / k
        check(p.stat().st_size == info["bytes"] and sha(p) == info["sha256"], k)
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    breaktime, cutoff = [
        int(np.datetime64(t, "m").astype(int)) for t in ("2021-01-01", "2022-10-01")
    ]
    early, later = [], []
    for prod, contract, period, split, start, count in json.loads(
        (folder / "runs.json").read_text()
    ):
        if split != "train" or period != 1 or prod in HELD:
            continue
        for j in range(start, start + count - 511, 512):
            a, b = tape[j, 0], tape[j + 511, 0]
            check(a < b < cutoff)
            if b < breaktime:
                early.append((prod, contract, j))
            elif a >= breaktime:
                later.append((prod, contract, j))
    manifest = json.loads((ROOT / "configs/windows.json").read_text())
    for key, rows in (("write", early), ("read", later)):
        check(manifest[key] == dict(n=len(rows), addresses=digest(rows)), key)
    check(np.diff(sorted(r[-1] for r in early + later)).min() >= 512)
    return tape, early, later


def verify():
    src = json.loads((ROOT / "release.json").read_text())
    for name, value in src["files"].items():
        check(sha(ROOT / name) == value, name)
    return sha(ROOT / "release.json")


def addresses(folder, tape, length):
    # Within a single prequalified same-contract run, at equal Beijing clock slots.
    days = {}
    cut = int(np.datetime64("2022-10-01", "m").astype(int))
    for p, c, n, split, begin, count in json.loads((folder / "runs.json").read_text()):
        if split != "train" or n != 1 or p in HELD or count < length:
            continue
        slot = tape[begin + length - 1 : begin + count, 0]
        for j in np.flatnonzero(slot % 1440 == 899):
            i = begin + int(j)
            t = int(tape[i + length - 1, 0])
            block = t // BLOCK
            if t >= cut or tape[i, 0] // BLOCK != block:
                continue
            key = (p, c, t)
            check(key not in days)
            days[key] = i
    table = {}
    for (p, c, t), i in days.items():
        u = t + 14 * 1440
        if (p, c, u) not in days or u // BLOCK != t // BLOCK:
            continue
        j = days[p, c, u]
        clock = tape[i : i + length, 0]
        if not np.array_equal(tape[j : j + length, 0] - 14 * 1440, clock):
            continue
        check(clock[-1] < tape[j, 0] and (np.diff(clock) > 0).all())
        key = (t, clock.tobytes())
        bank = table.setdefault(key, {})
        check((p, c) not in bank)
        bank[p, c] = (i, j)
    rows = []
    for (t, clock), bank in sorted(table.items()):
        members = sorted(bank)
        for k, p in enumerate(members):
            for q in members[k + 1 :]:
                if p[0] != q[0]:
                    rows.append((t // BLOCK, p[0], q[0], *bank[p], *bank[q]))
    return rows
