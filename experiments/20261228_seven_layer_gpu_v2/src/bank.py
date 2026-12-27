"""Bounded scratch space. Only derived encodings for a single frozen arm live here."""

import numpy as np
from .inference import batch, encode_batch
from .identity import atomic, read, stamp, check, save, digest
from .ladder import DESIGN
from .forecast import observed

FEATURES = {"content": 4093, "initial": 4093, "raw": 2048, "recent": 7, "scale": 1}


class Bank:
    def __init__(self, root, plan, arm, panel, net, zero):
        self.base = root / "scratch"
        rows = panel.bank.rows
        self.n = len(rows)
        self.parts = []
        for sl in batch(self.n, DESIGN["shard"]):
            folder = self.base / str(sl.start)
            bind = dict(plan=plan, arm=arm, rows=digest(rows[sl]))
            done = folder / "receipt.json"
            paths = {k: folder / (k + ".npy") for k in FEATURES}
            if done.exists():
                info = read(done)
                if info["bind"] != bind or set(info["files"]) != set(paths):
                    raise ValueError("training cache bound to other rows")
                for k, path in paths.items():
                    check(path, info["files"][k])
            else:
                self.encode(rows[sl], paths, panel, net, zero)
                info = dict(
                    bind=bind, files={k: stamp(path) for k, path in paths.items()}
                )
                save(done, info)
            self.parts.append((sl, paths, info, done))
            print("Verified training rows", arm, sl.stop, "/", self.n, flush=True)
        self.identity = digest([item[2] for item in self.parts])

    @staticmethod
    def encode(rows, paths, panel, net, zero):
        values = {k: np.empty((len(rows), d), dtype="f4") for k, d in FEATURES.items()}
        for sl in batch(len(rows)):
            q = panel.arrays(rows[sl])[0]
            z = encode_batch(net, q)
            fresh = encode_batch(zero, q)
            np.testing.assert_array_equal(z[:, :3], fresh[:, :3])
            past = observed(q, z[:, 3:], fresh[:, 3:])
            for k in values:
                values[k][sl] = past[k]
        for k, path in paths.items():
            with atomic(path) as temp:
                with temp.open("wb") as fh:
                    np.save(fh, values[k], allow_pickle=False)

    def chunks(self, key, idx):
        raw = "raw" if key == "close" else key
        if idx[0] < 0 or idx[-1] >= self.n or (np.diff(idx) <= 0).any():
            raise ValueError("training index")
        for sl, paths, info, _ in self.parts:
            a, b = np.searchsorted(idx, [sl.start, sl.stop])
            if a < b:
                values = np.load(paths[raw], mmap_mode="r", allow_pickle=False)
                if (
                    values.shape != (sl.stop - sl.start, FEATURES[raw])
                    or values.dtype != np.float32
                ):
                    raise ValueError("cache shape")
                if key == "close":
                    values = values[:, 3::4]
                yield slice(a, b), values[idx[a:b] - sl.start]

    def clear(self):
        # Invalidate the scratch receipt first. A crash can only cause regeneration.
        for _, paths, _, done in self.parts:
            done.unlink()
            for p in paths.values():
                p.unlink()
