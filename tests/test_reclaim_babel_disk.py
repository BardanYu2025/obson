"""Synthetic filesystem checks for the bounded AutoDL storage command."""

import fcntl
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "tools/reclaim_babel_disk.py"
SPEC = importlib.util.spec_from_file_location("reclaim_babel_disk", SCRIPT)
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.works = [self.root / n for n in TOOL.WORK_NAMES]
        for index, work in enumerate(self.works):
            data = b"old format" if index == 0 else b"identical cache"
            array = work / "s0001/1.npy"
            array.parent.mkdir(parents=True)
            array.write_bytes(data)
            (work / "catalogue.json").write_text(
                json.dumps(
                    {
                        "files": {
                            "s0001/1.npy": hashlib.sha256(data).hexdigest(),
                        }
                    }
                )
            )
            trained = work / "runs/seed-42/step-32768.pt"
            trained.parent.mkdir(parents=True)
            trained.write_bytes(b"trained model must stay")
        raw = self.root / "tqdata_2015/main/rb.parquet"
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b"raw market must stay")
        self.folder = self.works[0] / "preflights/preflight-123456abcdef"
        self.folder.mkdir(parents=True)
        (self.folder / "run.json").write_text(json.dumps({"stage": "preflight"}))
        (self.folder / "check.pt").write_bytes(b"one update preflight")
        self.archive = self.root / "download/preflight-123456abcdef-abcdef012345.tar.gz"
        self.archive.parent.mkdir()
        self.make_archive()
        self.protected = {
            p: p.read_bytes()
            for p in self.root.rglob("*")
            if p.is_file()
            and ("runs" in p.parts or "tqdata_2015" in p.parts or "download" in p.parts)
        }

    def make_archive(self):
        members = {"run/" + p.name: p.read_bytes() for p in self.folder.iterdir()}
        members["experiment/src/model.py"] = b"archived code"
        manifest = {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in members.items()
        }
        members["manifest.json"] = json.dumps(manifest).encode()
        with tarfile.open(self.archive, "w:gz") as output:
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                output.addfile(info, io.BytesIO(data))
        Path(str(self.archive) + ".json").write_text(
            json.dumps(
                {
                    "name": self.archive.name,
                    "bytes": self.archive.stat().st_size,
                    "sha256": hashlib.sha256(self.archive.read_bytes()).hexdigest(),
                }
            )
        )

    def execute(self, apply=True, success=True):
        args = [sys.executable, str(SCRIPT), "--root", str(self.root)]
        if apply:
            args.append("--apply")
        run = subprocess.run(args, text=True, capture_output=True)
        self.assertEqual(run.returncode == 0, success, run.stdout + run.stderr)
        return run

    def test_preserves_raw_trained_weights_and_archives_and_can_rerun(self):
        original = {p: p.read_bytes() for w in self.works for p in w.glob("s*/*.npy")}
        self.execute()
        self.assertFalse(self.folder.exists())
        self.assertTrue(
            (self.works[1] / "s0001/1.npy").samefile(self.works[2] / "s0001/1.npy")
        )
        self.assertFalse(
            (self.works[0] / "s0001/1.npy").samefile(self.works[1] / "s0001/1.npy")
        )
        for path, contents in {**original, **self.protected}.items():
            self.assertEqual(path.read_bytes(), contents)
        self.execute()
        for path, contents in self.protected.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_preview_keeps_cache_inodes_and_preflight_tree(self):
        before = {p: p.stat().st_ino for w in self.works for p in w.glob("s*/*.npy")}
        self.execute(apply=False)
        self.assertTrue(self.folder.is_dir())
        for p, inode in before.items():
            self.assertEqual(p.stat().st_ino, inode)

    def test_corrupt_array_stops_without_replacement(self):
        path = self.works[2] / "s0001/1.npy"
        path.write_bytes(b"wrong data")
        self.execute(success=False)
        self.assertEqual(path.read_bytes(), b"wrong data")
        self.assertTrue(self.folder.is_dir())

    def test_corrupt_archive_keeps_preflight(self):
        self.archive.write_bytes(b"broken")
        self.execute()
        self.assertTrue(self.folder.is_dir())

    def test_unarchived_file_keeps_entire_preflight(self):
        (self.folder / "unarchived.txt").write_text("unique evidence")
        self.execute()
        self.assertTrue((self.folder / "check.pt").is_file())
        self.assertEqual(
            (self.folder / "unarchived.txt").read_text(), "unique evidence"
        )

    def test_symlink_and_different_permissions_are_protected(self):
        path = self.works[2] / "s0001/1.npy"
        path.chmod(0o600)
        self.execute()
        self.assertFalse(path.samefile(self.works[1] / "s0001/1.npy"))
        path.unlink()
        path.symlink_to(self.works[1] / "s0001/1.npy")
        self.execute(success=False)
        self.assertTrue(path.is_symlink())

    def test_active_preflight_lock_stops_all_changes(self):
        with (self.works[0] / ".preflight.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.execute(success=False)
        self.assertFalse(
            (self.works[1] / "s0001/1.npy").samefile(self.works[2] / "s0001/1.npy")
        )
        self.assertTrue(self.folder.is_dir())

    def test_interrupted_replace_preserves_both_array_paths(self):
        before = {p: p.read_bytes() for w in self.works for p in w.glob("s*/*.npy")}
        with patch.object(
            TOOL.os, "replace", side_effect=OSError("simulated interruption")
        ):
            with self.assertRaises(OSError):
                TOOL.compact_arrays(self.works, True, lambda row: None)
        for p, contents in before.items():
            self.assertEqual(p.read_bytes(), contents)
        self.assertFalse(list(self.root.rglob(".babel-link-*")))


if __name__ == "__main__":
    unittest.main()
