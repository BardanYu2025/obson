"""Arithmetic on training-era prices. No torch or real networks."""

import hashlib
import json

import numpy as np
from checks import ROOT, sha


def windows(folder):
    for f, v in json.loads((ROOT / "configs/tape.json").read_text())["files"].items():
        assert sha(folder / f) == v["sha256"]
    tape = np.memmap(folder / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    ref = json.loads((ROOT / "configs/windows.json").read_text())
    pick = {"write": [], "read": []}
    cut = np.datetime64("2021-01-01", "m").astype(int)
    limit = np.datetime64("2022-10-01", "m").astype(int)
    for p, c, k, s, i, m in json.loads((folder / "runs.json").read_text()):
        if (
            s != "train"
            or k != 1
            or p in ("AP", "IM", "SR", "au", "eg", "jd", "nr", "sc")
        ):
            continue
        for j in range(i, i + m - 511, 512):
            assert tape[j + 511, 0] < limit
            if tape[j + 511, 0] < cut:
                key = "write"
            elif tape[j, 0] >= cut:
                key = "read"
            else:
                continue
            pick[key].append((p, c, j, i + m))
    data = []
    for name, rows in pick.items():
        ids = [r[:3] for r in rows]
        digest = hashlib.sha256(
            json.dumps(
                ids, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        assert ref[name] == dict(n=len(ids), addresses=digest)
        index = np.array([i for _, _, i in ids])
        assert (np.diff(index) >= 512).all()
        start, end = tape[index, 0], tape[index + 511, 0]
        cal = (np.asarray([v[0] for v in ids]), start, end)
        quotes = tape[index[:, None] + np.arange(512), 1:]
        assert quotes.min() > 0
        data.append(
            dict(
                index=index,
                stop=np.array([v[3] for v in rows]),
                calendar=cal,
                log=1e4 * np.log(quotes / 1e4),
            )
        )
    return tape, data
