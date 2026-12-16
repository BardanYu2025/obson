"""Exercise the Linux-style ASCII path even when the checkout contains Unicode."""

import os
import tempfile
from pathlib import Path

import pytest
import torch

from src import pack


@pytest.mark.parametrize("filename", ["step-6.pt", "example.pt"])
def test_atomic_torch_save_ascii_hidden_name(tmp_path, monkeypatch, filename):
    target = tmp_path / "seed-42" / filename
    real_save = torch.save
    original = tempfile.mkstemp
    observed = []

    def ascii_temp(*args, **kwargs):
        fd, path = original(*args, **kwargs)
        # The native path-based writer and the non-ASCII fallback differ.
        # A relative ASCII filename forces this test to cover the former case.
        name = os.path.relpath(path)
        assert name.isascii() and Path(name).name.startswith(".writing-")
        return fd, name

    def check(obj, stream):
        assert not isinstance(stream, (str, os.PathLike))
        assert stream.writable() and "b" in stream.mode
        assert Path(stream.name).name.startswith(".writing-")
        observed.append(stream)
        return real_save(obj, stream)

    monkeypatch.setattr(tempfile, "mkstemp", ascii_temp)
    monkeypatch.setattr(torch, "save", check)
    state = {"step": 6, "values": torch.arange(10)}
    pack.write_state(target, state)
    assert len(observed) == 1 and observed[0].closed
    loaded = torch.load(target, map_location="cpu", weights_only=True)
    assert loaded["step"] == 6 and torch.equal(loaded["values"], state["values"])
    assert not list(target.parent.glob(".writing-*"))


def test_write_failure_preserves_previous_checkpoint(tmp_path, monkeypatch):
    target = tmp_path / "step-6.pt"
    pack.write_state(target, {"step": 6})
    before = target.read_bytes()

    def broken_save(obj, stream):
        stream.write(b"incomplete")
        raise OSError("injected write failure")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError, match="injected write failure"):
        pack.write_state(target, {"step": 7})
    assert target.read_bytes() == before
    assert not list(tmp_path.glob(".writing-*"))
