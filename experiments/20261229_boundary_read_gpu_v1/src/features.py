"""Input side. The only path to the fitted readers is an owned 4093-column tensor."""

import numpy as np
import torch

from .data import quotes
from .frozen import fingerprint
from .identity import CFG, atomic, check, sha
from .inference import state_bytes, validate
from .prices import encode
from .verify import BASE, ORDER, WORK
from .writer import orth, write_record


def bank(arm, key, net, w):
    spec = ORDER["arms"][arm]["cache"][key]
    prev = BASE / "formal" / arm / (key + ".npy")
    p = WORK / "cache" / arm / (key + ".npy")
    if prev.is_file() and sha(prev) == spec["sha256"]:
        p = prev
    if not p.is_file():
        print("Regenerate immutable records", arm, key, flush=True)
        with atomic(p) as tmp:
            with tmp.open("wb") as f:
                np.save(f, encode(net, w.price), allow_pickle=False)
            check(tmp, spec)
    check(p, spec)
    z = np.load(p, allow_pickle=False)
    validate(z)
    assert len(z) == len(w) and (z[:, 0] == 512).all()
    np.testing.assert_array_equal(z[:, 1], w.price[:, 0, 0].astype(np.float32))
    return z


@torch.no_grad()
def writer(arm, name, device):
    meta = ORDER["arms"][arm]["writers"][name]
    p = WORK / "sealed" / arm / (name + ".pt")
    check(p, meta)
    s = torch.load(p, weights_only=True, map_location="cpu")
    assert s["identity"] == meta["identity"] and len(s["history"]) == meta["epoch"]
    assert (
        fingerprint(s["layer"]) == meta["weights"]
        and fingerprint(s["norm"]) == meta["norm"]
    )
    assert fingerprint(s["optimizer"]) == meta["adam"]
    mu, rms = (x.to(device) for x in s["norm"])
    a, b = (s["layer"][k].to(device) for k in ("weights", "bias"))
    assert (
        a.shape == (2, 4093, 4093)
        and b.shape == (2, 4093)
        and mu.shape == (4093,)
        and rms > 0
    )
    mats = [(orth(w), v.double()) for w, v in zip(a, b, strict=True)]
    return mu, rms, mats


def coordinates(w, name):
    # Absolute anchor cancels. Compute differences before the one FP32 conversion.
    log, _, raw = quotes(w)
    if name in ("previous", "field"):
        prior = log[:, :-1, 3:4] if name == "previous" else log[:, :-1]
        log[:, 1:] -= prior.clone()
        raw = log.float().flatten(1)
    else:
        assert name in ("raw", "raw_trained")
    return torch.nn.functional.pad(raw, (0, 4093 - raw.size(1)))


@torch.no_grad()
def features(name, z, w, params, device):
    assert name in CFG["representations"] and (params is not None) == (
        name in CFG["write"]
    )
    if name in ("previous", "field", "raw", "raw_trained"):
        x = coordinates(w, name).to(device)
        if name != "raw_trained":
            return x
        record = torch.cat((torch.zeros(len(x), 3, device=device), x), 1)
    else:
        # Remove the header before any learned transformation, not after the reader.
        record = torch.nn.functional.pad(
            torch.from_numpy(z[:, 3:].copy()).to(device), (3, 0)
        )
    if params is not None:
        record = torch.from_numpy(state_bytes(write_record(record, params))).to(device)
    # A contiguous allocation prevents access to header even via tensor storage.
    x = record[:, 3:].clone(memory_format=torch.contiguous_format)
    assert x.shape == (len(z), 4093) and torch.isfinite(x).all()
    return x
