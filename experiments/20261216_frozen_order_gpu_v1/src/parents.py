"""Only the two pinned final exports are eligible."""

import hashlib
import io
import json
import tarfile

from .identity import CFG, SOURCE


def fingerprint(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def checked_archive(folder, seed):
    spec = SOURCE["archives"][str(seed)]
    path = folder / spec["name"]
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Missing or incomplete original archive: {path}")
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != spec["sha256"]:
        raise ValueError(f"Parent SHA-256 mismatch: {path}")
    blobs = {}
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tf:
        for ent in tf:
            name = ent.name
            if (
                not ent.isfile()
                or name in blobs
                or name not in {*spec["members"], "members.json"}
            ):
                raise ValueError("Unexpected archive member")
            data = tf.extractfile(ent).read()
            if (
                name != "members.json"
                and dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                != spec["members"][name]
            ):
                raise ValueError(name)
            blobs[name] = data
    if (
        set(blobs) != {*spec["members"], "members.json"}
        or json.loads(blobs["members.json"]) != spec["members"]
    ):
        raise ValueError("Parent incomplete")
    meta = json.loads(blobs["latest.json"])
    plan = json.loads(blobs["plan.json"])
    if (
        meta != spec["latest"]
        or meta["seed"] != seed
        or meta["step"] != 4096
        or meta["file"] != "step-4096.pt"
        or meta["sha256"] != spec["members"][meta["file"]]["sha256"]
        or meta["plan"] != SOURCE["plan"]
        or meta["plan"] != spec["members"]["plan.json"]["sha256"]
        or plan["source"]["release"] != SOURCE["source_release"]
        or plan["source"]["commit"] != SOURCE["source_commit"]
        or plan.get("trial")
        or plan["protocol"]["arms"] != CFG["arms"]
        or meta["initial"] != plan["preflight"][str(seed)]["initial"]
    ):
        raise ValueError("Wrong seed, release, step, plan or archive")
    print(
        f"Verified seed {seed} step 4096, {len(spec['members'])} files, {path} SHA256 {spec['sha256']}",
        flush=True,
    )
    return blobs


def assert_frozen(model, expected):
    if (
        any(m.training for m in model.modules())
        or any(p.requires_grad or p.grad is not None for p in model.parameters())
        or fingerprint(model) != expected
    ):
        raise RuntimeError("Unexpected network mutation or gradient")


def restore(folder, seed, device):
    import numpy as np
    import torch

    from .data import as_inputs, digest
    from .net import Memory, prices

    # Hash the exact bytes consumed, never extract or execute archived sources.
    blobs = checked_archive(folder, seed)
    note = json.loads(blobs["latest.json"])

    def load(name):
        return torch.load(
            io.BytesIO(blobs[name]), weights_only=True, map_location="cpu"
        )

    state = load(note["file"])
    ex = load("example.pt")
    schedule = np.load(io.BytesIO(blobs["schedule.npy"]), allow_pickle=False)
    if (
        schedule.shape != (4096, 96)
        or digest(schedule) != note["exposure"]
        or any(state[k] != note[k] for k in ("initial", "seed", "step", "plan"))
        or ex["step"] != 4096
        or ex["seed"] != seed
        or "next" in ex
        or len(ex["output"]) != 6
        or state["arms"] != CFG["arms"]
        or len(state["states"]) != 2
    ):
        raise ValueError("Invalid checkpoint or witness")
    tensors = [torch.from_numpy(x).to(device) for x in as_inputs(ex["quotes"].numpy())]
    obs, local, _ = tensors
    models = {}
    for j, arm in enumerate(CFG["arms"]):
        torch.manual_seed(seed)
        initial = Memory(arm).eval().requires_grad_(False)
        # Only constant RoPE buffers may be copied. Different CPU math
        # implementations can round sin/cos differently. The original all-state
        # hash still must match, including every freshly initialized parameter.
        for name, buf in initial.named_buffers():
            if name not in ("summary.sin", "summary.cos"):
                raise ValueError("Unexpected non-parameter state")
            buf.copy_(state["states"][j][name])
        initial.to(device)
        assert_frozen(initial, note["initial"])
        trained = Memory(arm)
        trained.load_state_dict(state["states"][j], strict=True)
        trained.eval().requires_grad_(False).to(device)
        assert_frozen(trained, note["final"][j])
        with torch.inference_mode():
            h, u, _, raw_u, raw_h = trained.encode(local, obs, capture=True)
            hs, us = h.half(), u.half()
            if not torch.equal(raw_h.half(), hs) or not torch.equal(raw_u.half(), us):
                raise ValueError("Pre-cast instrumentation mismatch")
            replay = prices(trained.record.inverse(hs.float()))
            for actual, expected in zip(
                [hs, us, replay], ex["output"][3 * j : 3 * j + 3], strict=True
            ):
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        models[arm] = (trained, initial)
    return models
