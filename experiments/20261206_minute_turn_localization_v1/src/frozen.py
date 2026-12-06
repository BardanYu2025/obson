"""Read the exact source archives. No optimizer, encoder update or unpack to disk."""

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch

from .common import ROOT, digest, read_json
from .data import make_input, minute_rows, tensor_batch
from .experts import BlockExperts
from .moe import Embedding
from .p3 import StateModel
from .views import sample

CFG = read_json(ROOT / "configs/diagnostic.json")
PANELS = json.loads(gzip.decompress((ROOT / "configs/panels.json.gz").read_bytes()))


def verified_source(name, folder, stats, device):
    pin = CFG["assets"][name]
    path = Path(folder) / pin["name"]
    if not path.is_file() or digest(path) != pin["sha256"]:
        raise ValueError(f"Missing or incorrect original final archive: {path}")
    with tarfile.open(path, "r:gz") as tar:

        def get(member):
            return tar.extractfile(member).read()

        seal = get("experiment/release.json")
        if hashlib.sha256(seal).hexdigest() != pin["release"]:
            raise ValueError("Source release mismatch")
        index = json.loads(get("run/checkpoints.json"))["last"]
        raw = get("run/" + index["path"])
        if hashlib.sha256(raw).hexdigest() != index["sha256"]:
            raise ValueError("Source weights mismatch")
        checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        del raw
        complete = json.loads(get("run/complete.json"))
        if (
            index["step"] != pin["steps"]
            or checkpoint["step"] != index["step"]
            or checkpoint["run"] != complete["run"]
        ):
            raise ValueError("Source run or step mismatch")
        saved = dict(
            np.load(io.BytesIO(get("run/endpoint-evidence.npz")), allow_pickle=False)
        )
    arm, seed = name.split("-")
    if arm == "P3":
        model = StateModel("P3", stats)
        model.history.detail = BlockExperts(768, "fixed", CFG["detail_scale"])
    else:
        model = Embedding("moe", stats, int(seed))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval().requires_grad_(False).to(device), saved


def panel_digest(data):
    h = hashlib.sha256()
    for key in CFG["panel_keys"]:
        arr = np.ascontiguousarray(data[key])
        h.update(key.encode())
        h.update(arr.dtype.str.encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def price_from_p3(values, anchor):
    close, body, upper, lower = values[:, :4].double().unbind(-1)
    opening = close - body
    logs = torch.stack(
        (
            opening,
            torch.maximum(opening, close) + upper,
            torch.minimum(opening, close) - lower,
            close,
        ),
        -1,
    )
    return anchor * logs.exp()


@torch.no_grad()
def extract(model, corpus, stats, members, ticks, split, device):
    old = isinstance(model, StateModel)
    buffer = {}
    # Match the archived decision replay's forward batch sizes exactly.
    batch_size = 8 if old else (1 if split == 1 else 4)
    for start in range(0, len(members), batch_size):
        samples, rows, inputs, anchors, tick, wall, truth = [], [], [], [], [], [], []
        for sid, end, week in members[start : start + batch_size]:
            sh = corpus.shard(sid)
            if sh.flags[end, 0] != split or (sh.trade_day[end] + 3) // 7 != week:
                raise ValueError("Window split or week changed")
            s = sample(sh, end, stats)
            ix = minute_rows(s)
            if (
                not np.isfinite(s.target[ix, 0]).all()
                or not np.isfinite(s.physical[ix, :4]).all()
            ):
                raise ValueError("Incomplete price window")
            samples.append(s)
            rows.append(ix)
            inputs.append(make_input(s, sh, end))
            anchors.append(s.anchor)
            tick.append(ticks[str(sid)])
            wall.append(s.geom[ix, 3])
            truth.append(s.physical[ix, :4])
        ids = torch.as_tensor(np.asarray(rows), device=device)
        b = torch.arange(len(samples), device=device)[:, None]
        anchor = torch.tensor(anchors, dtype=torch.float64, device=device)
        captured = []
        if old:
            # The normal P3 forward applies the final norm only to its terminal token.
            # Capture the 64 actual token outputs immediately before the final reduction.
            hook = model.encoder.layers[-1].register_forward_hook(
                lambda mod, args, out: captured.append(out[0][b, ids].float())
            )
        else:
            hook = model.norm.register_forward_hook(
                lambda mod, args, out: captured.append(out[b, ids].float())
            )
        try:
            if old:
                z = model.encode(samples)
                tables = [
                    (s.query, s.period, s.current, s.block, s.slot, ix)
                    for s, ix in zip(samples, rows)
                ]
                answers = model.read_ragged(z, tables)
                base = torch.stack(
                    [
                        price_from_p3(post, an)
                        for (post, _, _), an in zip(answers, anchor)
                    ]
                )
            else:
                batch = tensor_batch(inputs, device)
                z, _ = model.encode(batch)
                base = model.prices(z, batch["query"], anchor)
        finally:
            hook.remove()
        if len(captured) != 1 or captured[0].shape != (len(samples), 64, 768):
            raise ValueError("Incorrect pre-pooling read")
        values = dict(
            z=z,
            h=captured[0],
            base=base,
            anchor=anchor,
            tick=torch.tensor(tick, device=device, dtype=torch.float64),
            truth=torch.as_tensor(np.array(truth), device=device),
            wall=torch.as_tensor(np.array(wall), device=device),
            query=torch.as_tensor(
                np.stack([v["query"] for v in inputs]), device=device
            ),
        )
        for key, value in values.items():
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite frozen tensor: {key}")
            buffer.setdefault(key, []).append(value)
    return {k: torch.cat(v) for k, v in buffer.items()}


def check_replay(bank, saved, old):
    if panel_digest(saved) != CFG["panel_sha256"]:
        raise ValueError("Wrong archived evaluation panel")
    np.testing.assert_array_equal(saved["source"], [a[0] for a in PANELS["decision"]])
    np.testing.assert_array_equal(saved["row"], [a[1] for a in PANELS["decision"]])
    for key, archived in [
        ("truth", "truth"),
        ("anchor", "anchor"),
        ("tick", "tick"),
        ("wall", "wall"),
    ]:
        np.testing.assert_array_equal(bank[key].cpu().numpy(), saved[archived])
    # PyTorch vs NumPy exp in the legacy physical-price conversion may differ by a few ULP.
    np.testing.assert_allclose(
        bank["base"].cpu().numpy(),
        saved["post" if old else "price"],
        rtol=1e-11,
        atol=1e-10,
    )
    np.testing.assert_array_equal(bank["z"].cpu().numpy(), saved["state"])
