"""Load only the two pinned parent models, plus their original development predictions."""

import shutil
import tarfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .common import sha
from .market import CONFIG
from .model import Learner


@contextmanager
def assets(parent, work, seed):
    spec = CONFIG["parents"][str(seed)]
    folder = parent / f"seed-{seed}"
    files = {
        "checkpoint.pt": (folder / "step-32768.pt", spec["checkpoint_sha256"]),
        "development/prices-1.npz": (
            folder / "development/prices-1.npz",
            spec["price_sha256"],
        ),
    }
    with TemporaryDirectory(dir=work) as tmp:
        paths = {name: p for name, (p, _) in files.items() if p.is_file()}
        missing = files.keys() - paths.keys()
        if missing:
            archive = parent / "download" / spec["archive"]
            if not archive.is_file():
                archive = parent / spec["archive"]
            if not archive.is_file():
                raise FileNotFoundError(
                    f"Need the completed seed-{seed} files or {spec['archive']} under {parent} or its download directory"
                )
            if sha(archive) != spec["archive_sha256"]:
                raise ValueError(f"Parent archive digest mismatch: {archive}")
            with tarfile.open(archive, "r|gz") as tf:
                for m in tf:
                    if m.name in missing:
                        if not m.isfile() or m.name in paths:
                            raise ValueError("Unexpected parent member")
                        if shutil.disk_usage(tmp).free < m.size:
                            raise OSError(
                                f"Unpacking {m.name} requires {m.size / 2**30:.2f} GiB free under {work}"
                            )
                        path = Path(tmp) / Path(m.name).name
                        with tf.extractfile(m) as src, path.open("wb") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
                        paths[m.name] = path
                    if paths.keys() == files.keys():
                        break
        for name, (_, digest) in files.items():
            if name not in paths or sha(paths[name]) != digest:
                raise ValueError(f"Seed {seed} missing or mismatched: {name}")
        yield paths["checkpoint.pt"], paths["development/prices-1.npz"]


def load_parent(path, seed, device):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if (
        ck["seed"] != seed
        or ck["step"] != 32768
        or ck["identity"] != CONFIG["identity"]
        or ck["exposure_sha256"] != CONFIG["final_exposure_sha256"]
    ):
        raise ValueError("Not the audited seed and step")
    net = Learner().to(device)
    net.load_state_dict(ck["model"], strict=True)
    return net.eval().requires_grad_(False)


def verify_reference(path, panel, market):
    with np.load(path, allow_pickle=False) as f:
        for name, field in (
            ("addresses", "addresses"),
            ("whole_block", "inside"),
            ("market_block", "blocks"),
        ):
            np.testing.assert_array_equal(f[name], panel[field])
        np.testing.assert_array_equal(
            f["match"], [d if d is not None else [-1, -1] for d in panel["donors"]]
        )
        rows = np.stack([market.get(a, "development") for a in panel["addresses"]])
        np.testing.assert_array_equal(f["true"], rows["value"][..., :4])
        np.testing.assert_array_equal(f["time"], rows["time"])
        return f["state"], f["shuffle"]
