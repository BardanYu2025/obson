"""Only data files and serving parameters in the pinned exports may be read. Never execute bundled code."""

import tarfile
import hashlib
import struct
import shutil
from pathlib import Path
import numpy as np
import torch
from .identity import SOURCE, CFG, atomic, check, sha, read

DTYPE = np.dtype([("time", "<i4"), ("value", "<f8", 7)])


def preserve(download, out):
    # Four exact original containers plus their original transfer receipts, no raw market cache.
    files = {}
    for v in SOURCE["archive"]["weights"].values():
        archive = download / v["name"]
        check(archive, v)
        receipt = download / (v["name"] + ".json")
        if sha(receipt) != v["receipt_sha256"] or not read(receipt)["clean_restore"]:
            raise ValueError("Missing original receipt or restore proof")
        files[archive.name] = archive
        files[receipt.name] = receipt
    if not out.exists():
        with atomic(out) as tmp, tarfile.open(tmp, "w") as arc:
            for k, path in files.items():
                arc.add(path, arcname=k, recursive=False)
    verify_backup(out)


def verify_backup(path):
    expected = {}
    for v in SOURCE["archive"]["weights"].values():
        expected[v["name"]] = v["sha256"]
        expected[v["name"] + ".json"] = v["receipt_sha256"]
    with tarfile.open(path, "r:") as src:
        for m in src:
            if not m.isfile() or m.name not in expected:
                raise ValueError(m.name)
            with src.extractfile(m) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected.pop(m.name):
                    raise ValueError(m.name)
    if expected:
        raise ValueError("Incomplete offline copy")
    print("Verified four original exports and receipts", path, sha(path), flush=True)


def import_parent(download, seed, dest):
    spec = SOURCE["parents"][f"event-{seed}"]
    archive = download / spec["name"]
    check(archive, spec)
    dest.mkdir(exist_ok=True, parents=True)
    remaining = set(spec["members"])
    with tarfile.open(archive, "r:gz") as data:
        for m in data:
            if m.name not in spec["members"]:
                continue
            if (
                m.name not in remaining
                or not m.isfile()
                or m.size != spec["members"][m.name]["bytes"]
            ):
                raise ValueError("Bad parent member")
            k = Path(m.name).name
            path = dest / k
            if not path.exists():
                with (
                    data.extractfile(m) as src,
                    atomic(path) as tmp,
                    tmp.open("wb") as f,
                ):
                    shutil.copyfileobj(src, f)
                    f.flush()
                    check(tmp, spec["members"][m.name])
            check(path, spec["members"][m.name])
            remaining.remove(m.name)
    last = read(dest / "latest.json")
    if (
        remaining
        or last["step"] != 12288
        or last["sha256"] != spec["checkpoint"]
        or last["identity"]["seed"] != seed
    ):
        raise ValueError("Wrong frozen checkpoint")
    return dest


class Cache:
    def __init__(self, folder):
        for k, h in SOURCE["cache"].items():
            if sha(folder / k) != h:
                raise ValueError("Cache mismatch: " + k)
        self.runs = read(folder / "catalog.json")["runs"]
        self.data = np.memmap(folder / "bars.bin", dtype=DTYPE, mode="r")

    def get(self, addr, split, period=None):
        i, j = map(int, addr)
        if not 0 <= i < len(self.runs):
            raise ValueError("Invalid run")
        product, _, per, part, start, n = self.runs[i]
        count = 513 if split == "train" else 512
        if (
            split not in ("train", "development")
            or split != part
            or j < 0
            or j + count > n
            or (period is not None and per != period)
            or product in {"IF", "SA", "lh", "sn", "OI"}
        ):
            raise ValueError("Forbidden market address")
        return self.data[start + j : start + j + 512]["value"][:, :4]


def schedule(m):
    pools = {}
    for per in CFG["periods"]:
        symbols = {}
        for index, (name, _, period, partition, _, n) in enumerate(m.runs):
            if partition == "train" and period == per and n >= 513:
                symbols.setdefault(name, []).append((index, n - 512))
        pools[per] = [
            (np.asarray(q)[:, 0], np.cumsum(np.asarray(q)[:, 1]))
            for _, q in sorted(symbols.items())
        ]
    digest = bytes(32)
    rows = []
    for step in range(1, 12289):
        rng = np.random.default_rng([CFG["sampling_seed"], step])
        batch = []
        for i, per in enumerate(CFG["periods"]):
            bank = pools[per]
            for group in rng.choice(
                len(bank), 5 + int((step + i) % 3 == 0), replace=False
            ):
                idx, cum = bank[group]
                u = rng.integers(cum[-1])
                pos = cum.searchsorted(u, side="right")
                batch.append(
                    (int(idx[pos]), int(u - (0 if pos == 0 else cum[pos - 1])))
                )
        digest = hashlib.sha256(
            digest + b"".join(struct.pack(">II", *v) for v in batch)
        ).digest()
        rows.extend(batch)
    if digest.hex() != CFG["exposure"] or len(rows) != CFG["steps"] * CFG["batch"]:
        raise ValueError("Unexpected address stream")
    return np.array(rows, dtype=np.int64).reshape(CFG["steps"], CFG["batch"], 2)


def batch(cache, rows, device):
    x = np.stack([cache.get(a, "train") for a in rows])
    return torch.as_tensor(np.log(x) * 1.0e4, device=device)


def development(cache, directory, period):
    with np.load(directory / f"prices-{period}.npz", allow_pickle=False) as f:
        ok = f["whole_block"]
        if ok.dtype != bool or ok.sum() != {1: 238, 5: 95, 15: 45}[period]:
            raise ValueError("Bad paired support")
        addresses = f["addresses"][ok]
        truth = np.stack([cache.get(a, "development", period) for a in addresses])
        if not np.array_equal(truth, f["true"][ok]):
            raise ValueError("Changed evaluation target")
        return dict(
            address=addresses,
            truth=truth,
            blocks=f["market_block"][ok],
            old=f["prediction"][ok],
            dct=f["dct"][ok],
            shuffle=f["shuffle"][ok],
            memory=f["embedding"][ok],
            time=f["time"][ok],
            contract=f["contract"][ok],
        )


@torch.no_grad()
def replay(encoder, original, cache, directory, device):
    # Use the same chunks, including unpaired rows, as the archived inference.
    # Outputs are checked here for identity only, never used to adjust the model.
    maxerr = 0.0
    for per in CFG["periods"]:
        with np.load(directory / f"prices-{per}.npz", allow_pickle=False) as f:
            x = f["true"]
            ref = f["embedding"]
            prices = f["prediction"]
            for i in range(0, len(x), 8):
                sel = slice(i, i + 8)
                z = encoder(torch.tensor(np.log(x[sel]) * 1.0e4, device=device))
                if not np.array_equal(z.cpu().numpy(), ref[sel]):
                    raise ValueError(
                        f"Frozen 32-row replay differs, {per} min at {i}. Check CUDA stack."
                    )
                base = original(z).cpu().numpy()
                err = float(
                    abs(1.0e4 * np.log(prices[sel] / x[sel, :1, :1]) - base).max()
                )
                if not np.isfinite(err) or err > 0.005:
                    raise ValueError(f"Original price replay differs by {err} log bp")
                maxerr = max(maxerr, err)
        development(cache, directory, per)
    return maxerr
