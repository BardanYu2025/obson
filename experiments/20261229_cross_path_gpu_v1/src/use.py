"""Apply the joint writer from an unpacked, verified complete export. No optimizer or fitted reader."""

import tarfile
import torch
import numpy as np
from .identity import read, check
from .model import Model
from .verify import PARENTS
from .frozen import fingerprint, load
from .bank import params, encode_queries
from .inference import device, state_bytes, validate
from .writer import write_record, reconstructed
from .questions import TRAIN, TEST, TASKS
from .prices import encode
from .train import project, question, contrast
from .identity import CFG


def restore_export(folder, parent, dev):
    if parent not in CFG["arms"]:
        raise ValueError("Unknown parent")
    ref = PARENTS["arms"][parent]["export"]
    path = folder / "parent" / ref["name"]
    check(path, ref)
    model = Model().to(dev)
    with tarfile.open(path, "r:gz") as tar:
        model.load_state_dict(load(tar.extractfile("public.pt").read()))
    model.eval().requires_grad_(False)
    result = read(folder / parent / "result.json")
    assert fingerprint(model) == result["checks"]["parent"]
    f = folder / parent / "joint"
    meta = read(f / "latest.json")
    assert meta["step"] == CFG["epochs"] * CFG["steps_per_epoch"]
    assert meta["file"] in ("state-0.pt", "state-1.pt")
    check(f / meta["file"], meta)
    s = torch.load(f / meta["file"], weights_only=True, map_location="cpu")
    assert (
        fingerprint(s["layer"]) == meta["weights"]
        and fingerprint(s["norm"]) == meta["norm"]
    )
    return model, params(s["layer"], s["norm"], dev)


@torch.no_grad()
def remember(model, p, q):
    z = torch.from_numpy(encode(model, q)).to(device(model))
    saved = state_bytes(write_record(z, p))
    validate(saved)
    return saved


def recover(model, p, saved):
    return reconstructed(saved, model, p)


def direction(variants):
    # [B,7,D] native and six question-only variants.
    q = question(variants[None].double())[0]
    d = contrast(q)
    small = d.norm(dim=-1) < CFG["weak"] * q.norm(dim=-1).mean(-1)
    return d.masked_fill(small[..., None], 0), small


@torch.no_grad()
def ask(model, p, example, span, task):
    if example.shape != (1, 512, 4) or span not in TRAIN + TEST or task not in TASKS:
        raise ValueError("Need one complete example, known span and bow/order task")
    x = torch.as_tensor(example, dtype=torch.double, device=device(model))
    v = project(encode_queries(model, x.log(), span)[0], p).float()
    base = torch.from_numpy(remember(model, p, example)[:, 3:]).to(x.device)
    d, _ = direction(torch.cat([base, v])[None])
    return d[TASKS.index(task), 0].cpu().numpy()


def compare(d, candidates):
    validate(candidates)
    if not np.all(candidates[:, 0] == 512) or d.shape != (4093,):
        raise ValueError("invalid retrieval input")
    return candidates[:, 3:].astype(np.float64) @ d
