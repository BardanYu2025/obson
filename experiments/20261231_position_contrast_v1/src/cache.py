"""Read the original shards or unpack the named parts of the verified archive in temporary space."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
import shutil
import numpy as np
from base import read, sha, ensure, ROOT, norm
from support import npfile


def shards(name, n=35097, m=23004):
    for a, b in ((0, m), (m, n)):
        for start in range(a, b, 1024):
            yield (
                Path(name) / f"part-{start:06}.npz",
                slice(start, min(b, start + 1024)),
            )


@contextmanager
def directory(work, arms):
    src = set(read(ROOT / "configs/archive.json")["files"])
    mapping = {k: k for k in src}
    for name in arms:
        for p, _ in shards(name):
            for f in (p, p.with_suffix(".receipt.json")):
                mapping["cache/" + str(f)] = str(f)
    if all((work / f).is_file() for f in mapping.values()):
        yield work
        return
    archive = work / "download/gallery-v2-full.tar.gz"
    info = read(archive.with_name(archive.name + ".json"))
    ensure(
        info["name"] == archive.name
        and archive.stat().st_size == info["bytes"]
        and sha(archive) == info["sha256"],
        "full archive",
    )
    ensure(
        shutil.disk_usage(work.parent).free >= 4 * 2**30,
        "need 4 GiB scratch for full archive",
    )
    with TemporaryDirectory(dir=work.parent) as t, tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            f = mapping.pop(item.name, None)
            if f is None:
                continue
            ensure(
                item.isfile() and 0 <= item.size <= 128 * 2**20, "unsafe archive member"
            )
            p = Path(t) / f
            p.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(item) as a, p.open("xb") as b:
                shutil.copyfileobj(a, b)
        ensure(not mapping, "missing members")
        yield Path(t)


def load(work, arm, idx, z):
    offsets = idx["offsets"]
    n = len(offsets)
    m = n - len(z)
    plan = sha(work / "plan.json")
    v = np.empty((n, 2048 if arm == "price" else 4093), dtype="f4")
    for p, sl in shards(arm, n, m):
        path = work / p
        stage = read(path.with_suffix(".receipt.json"))
        ensure(
            stage["identity"] == dict(plan=plan, arm=arm, stage=p.name),
            "wrong identity",
        )
        ensure(
            stage["file"] == dict(bytes=path.stat().st_size, sha256=sha(path)), str(p)
        )
        block = npfile(path)
        np.testing.assert_array_equal(block["offsets"], offsets[sl])
        a = block["v"]
        ensure(
            a.shape == v[sl].shape and a.dtype == v.dtype and np.isfinite(a).all(),
            "invalid vectors",
        )
        v[sl] = a
    for i in range(0, len(z), 128):
        s = slice(i, i + 128)
        values = np.einsum(
            "ni,nki->nk",
            norm(v[m:][s].astype(float)),
            norm(v[idx["eight"][s]].astype(float)),
        )
        np.testing.assert_allclose(values, z[s], rtol=0, atol=1e-10)
    return v
