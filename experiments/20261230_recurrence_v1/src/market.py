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


def schedule(tape, early, later):
    def banks(records):
        out = {}
        for prod, _, i in records:
            out.setdefault((int(tape[i + 511, 0] // BLOCK), prod), []).append(i)
        return out

    before, after = banks(early), banks(later)
    periods = sorted({k for k, _ in after})
    ref = {k: [] for k in periods}
    for j, b in enumerate(sorted({k for k, _ in before})):
        for (block, p), addr in sorted(before.items()):
            if block == b and len(addr) >= 8:
                ref[periods[j % len(periods)]].append((p, addr))
    rng = np.random.default_rng(19401)
    table, labels, times = [], [], []
    for (t, p), arr in sorted(after.items()):
        choices = [(a, bank) for a, bank in ref[t] if a != p]
        for q in arr:
            other, bank = choices[rng.integers(len(choices))]
            ids = rng.choice(bank, 8, replace=False)
            check(other != p and tape[ids + 511, 0].max() < tape[q, 0])
            table.append([q, *ids])
            labels.append(p)
            times.append(t)
    ix, b = np.array(table, dtype="<i8"), np.array(times)
    check(len(np.unique(ix[:, 0])) == len(later))
    check(
        sum(len(np.unique(ix[b == k, 1:])) for k in periods)
        == len(np.unique(ix[:, 1:]))
    )
    return ix, b, np.array(labels)
