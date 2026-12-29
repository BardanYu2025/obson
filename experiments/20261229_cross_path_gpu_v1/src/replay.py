"""Run from a fresh Python process. Replay proof inputs only, never optimize a real checkpoint in-place."""

from pathlib import Path
import sys
import torch
from .identity import read, check, save, stamp
from .runtime import setup
from .frozen import load, fingerprint
from .model import Model
from .inference import decode, state_bytes
from .writer import write_record, recover_record
from .train import fresh, reload, update, states
from .bank import params


@torch.no_grad()
def proof(net, z, mapping):
    out = {}
    for name, p in mapping.items():
        values = torch.from_numpy(state_bytes(write_record(z, p))).to(z.device)
        old = recover_record(values, p)
        out[name] = dict(
            saved=fingerprint(values),
            price=fingerprint(torch.from_numpy(decode(net, state_bytes(old)))),
        )
    return out


def main(folder, public):
    dev, hardware = setup(replay=True)
    path = folder / "proof.pt"
    check(path, read(folder / "proof.json"))
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["ident"] == hardware
    root = Model().to(dev)
    root.load_state_dict(load(public.read_bytes()))
    root.eval().requires_grad_(False)
    assert fingerprint(root) == data["parent"]
    for name, info in data["runs"].items():
        sub = folder / name
        meta = read(sub / "latest.json")
        assert meta == info["receipt"]
        check(sub / meta["file"], meta)
        s = torch.load(sub / meta["file"], map_location="cpu", weights_only=True)
        m, opt = fresh(s["layer"], dev)
        norm = tuple(u.to(dev) for u in s["norm"])
        del s
        reload(sub, meta["identity"], m, opt, norm)
        p = params(m.state_dict(), norm, dev)
        if name != "raw_joint":
            assert proof(root, data["z"].to(dev), {name: p})[name] == info["roundtrip"]
        if "next" in info:
            update(
                m,
                opt,
                norm,
                tuple(v.to(dev) for v in data["sample"]),
                name,
                meta["step"],
            )
            assert states(m, opt, meta["step"] + 1) == info["next"]
        del p, m, opt
    save(
        folder / "fresh.json", dict(proof=stamp(path), ok=True, runs=list(data["runs"]))
    )
    print(
        "Verified independent price replay, parameters and optimizer",
        list(data["runs"]),
        flush=True,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
