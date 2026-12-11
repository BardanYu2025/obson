import errno
import json
from pathlib import Path

import pytest

from src.cli import reuse_prepared
from src.common import sha


def assets(source):
    cache = source / "cache"
    cache.mkdir(parents=True)
    (cache / "bars.bin").write_bytes(b"immutable synthetic market rows")
    (cache / "catalog.json").write_text(
        json.dumps({"bars_sha256": sha(cache / "bars.bin")})
    )
    (source / "qualification.json").write_text('{"rows":1}')
    (source / "seed-42").mkdir()
    (source / "seed-42/step-256.pt").write_bytes(b"excluded")
    return {
        "catalog_sha256": sha(cache / "catalog.json"),
        "qualification_sha256": sha(source / "qualification.json"),
    }


@pytest.mark.parametrize("same_disk", (True, False))
def test_only_the_qualified_market_is_reused_once(tmp_path, monkeypatch, same_disk):
    source, work = tmp_path / "old", tmp_path / "new"
    approved = assets(source)
    work.mkdir()
    if same_disk:
        (work / "cache").mkdir()
        (work / "cache/catalog.json").hardlink_to(source / "cache/catalog.json")
    else:

        def different_disks(*args):
            raise OSError(errno.EXDEV, "different filesystems")

        monkeypatch.setattr(Path, "hardlink_to", different_disks)
    reuse_prepared(source, work, approved)
    for key in ("cache/bars.bin", "cache/catalog.json", "qualification.json"):
        assert (work / key).read_bytes() == (source / key).read_bytes()
        assert (work / key).samefile(source / key) == same_disk
    assert not (work / "seed-42").exists()
    reuse_prepared(tmp_path / "unavailable-old-dir", work, approved)


@pytest.mark.parametrize(
    "name", ("cache/catalog.json", "cache/bars.bin", "qualification.json")
)
def test_corrupt_source_is_rejected_before_publishing_any_market_input(tmp_path, name):
    source, work = tmp_path / "old", tmp_path / "new"
    approved = assets(source)
    work.mkdir()
    (source / name).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="cache reuse"):
        reuse_prepared(source, work, approved)
    assert list(work.iterdir()) == []


def test_foreign_work_is_protected_and_owned_restarts_use_same_release(tmp_path):
    from src.cli import bind_work

    work = tmp_path / "owned"
    work.mkdir()
    bind_work(work, "releaseA")
    bind_work(work, "releaseA")
    with pytest.raises(ValueError, match="another experiment"):
        bind_work(work, "releaseB")
    foreign = tmp_path / "old"
    foreign.mkdir()
    (foreign / "seed-42").mkdir()
    with pytest.raises(ValueError, match="unrelated"):
        bind_work(foreign, "releaseA")
    assert not (foreign / "experiment-owner.json").exists()
