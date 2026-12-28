"""After all budgeted updates only. New readers never backpropagate to saved records."""

import numpy as np
import torch
from .data import quotes
from .identity import CFG, save
from .train import params, read_snapshot, store
from .writer import write_record, position
from .questions import labels, probe, decide, read_fit, answer
from .prices import encode, interaction
from .inference import device


def representations(records, raw, arms, dev):
    z = torch.from_numpy(records).to(dev)
    raw = torch.nn.functional.pad(raw.to(dev), (0, z.shape[1] - 3 - raw.shape[1]))
    assert z.size(1) == raw.size(1) + 3 == 3 + len(arms["fixed"][0])
    yield "original", z[:, 3:]
    yield "rotation", write_record(z, arms["fixed"], True)[:, 3:]
    yield "raw", raw
    for name in CFG["write"]:
        r = torch.cat([z[:, :3], raw], 1) if name == "raw_trained" else z
        yield name, write_record(r, arms[name])[:, 3:]


def scalar_error(x, t, y, truth):
    model, _ = read_fit(x, y.to(x.device))
    return float((answer(t, model).cpu() - truth).abs().mean())


def intervention_set(net, w):
    # No answer selection. Only input OHLC, transformed in log price about a common pivot.
    q = w.price[np.random.default_rng(5217).permutation(len(w))[:128]]
    pivot = q[:, 255:256, 3:4]

    def flip(a):
        return pivot**2 / a[:, :, [0, 2, 1, 3]]

    left, r = np.split(q, 2, 1)
    a = np.stack(
        [
            np.concatenate([u, v], axis=1)
            for u in (left, flip(left))
            for v in (r, flip(r))
        ],
        1,
    )
    from .data import Windows

    a = a.reshape(-1, 512, 4)
    x, _, raw = quotes(Windows(None, None, np.arange(len(a)), a, None))
    tr = position(x[:, -128:], x[:, 128:256])[1]
    return encode(net, a), raw, interaction(tr.reshape(-1, 4, tr.shape[1]))


def interaction_error(x, model, truth):
    mu, coef, avg = model
    pred = (
        answer(x, (mu, coef[:, 512:1024], avg[512:1024]))
        .cpu()
        .reshape(len(truth), 4, -1)
    )
    return float(
        (interaction(pred) - truth).square().sum()
        / truth.square().sum().clamp_min(1e-20)
    )


def all_scores(net, folder, fit_w, fit_z, test_w, test_z, transfer, transfer_z, arms):
    dev = device(net)
    y, t = labels(fit_w), labels(test_w)
    ty = labels(transfer, False)
    brief = {k: y[k] for k in ty}
    _, s, raw = quotes(fit_w)
    _, s2, raw2 = quotes(test_w)
    raw3 = quotes(transfer)[2]
    a, araw, truth = intervention_set(net, test_w)
    out = {
        "scale_only_amplitude_mae_bp": scalar_error(
            s[:, None].to(dev), s2[:, None].to(dev), y["amplitude"], t["amplitude"]
        )
    }
    rows = {}
    for (name, x), (k, h), (j, b), (r, m) in zip(
        representations(fit_z, raw, arms, dev),
        representations(test_z, raw2, arms, dev),
        representations(transfer_z, raw3, arms, dev),
        representations(a, araw, arms, dev),
        strict=True,
    ):
        assert name == k == j == r
        print("Independent readout", name, flush=True)

        def persist(obj):
            if name == "trained":
                store(folder / "reader.pt", obj)
            model = tuple(v.to(dev) for v in obj["coefficients"])
            out.setdefault("interaction", {})[name] = interaction_error(m, model, truth)

        out[name], rows[name] = probe(x, h, y, t, test_w, persist)
        out[name]["scale_plus_content_amplitude_mae_bp"] = scalar_error(
            torch.cat([x, s[:, None].to(dev)], 1),
            torch.cat([h, s2[:, None].to(dev)], 1),
            y["amplitude"],
            t["amplitude"],
        )
        out[name]["transfer_train_era"] = probe(x, b, brief, ty, transfer, full=False)[
            0
        ]["all"]
    for k in ("background_error", "balanced", "four"):
        # Quantization or near-zero sign ties can cause a few calls to flip.
        if abs(out["original"]["all"][k] - out["rotation"]["all"][k]) > 0.001:
            raise ValueError("rotation control mismatch " + k)
    out["verdict"] = decide(test_w, rows)
    from .identity import atomic

    with atomic(folder / "mothers.npz") as f:
        with f.open("wb") as stream:
            np.savez_compressed(
                stream, blocks=test_w.blocks, products=test_w.product, **rows
            )
    save(folder / "relations.json", out)
    return out


def curves(folder, fit_w, fit_z, dev_w, dev_z, arms, dev):
    # Fixed, address-only samples. All checkpoints are diagnostics after the locked endpoint.
    ids = np.random.default_rng(4011).permutation(len(dev_w))[:2048]
    w = dev_w.take(ids)
    y, t = labels(fit_w, False), labels(w, False)
    raw = quotes(fit_w)[2]
    raw2 = quotes(w)[2]
    out = {}
    for epoch in CFG["curve"]:
        readers = {
            k: params(read_snapshot(folder / k / f"axis-{epoch}.pt"), arms[k][:2], dev)
            for k in CFG["write"]
        }
        line = {}
        for (name, x), (k, h) in zip(
            representations(fit_z, raw, readers, dev),
            representations(dev_z[ids], raw2, readers, dev),
            strict=True,
        ):
            assert k == name
            if epoch and name in ("raw", "original", "rotation", "fixed"):
                continue
            line[name] = probe(x, h, y, t, w, full=False)[0]["all"]
            if epoch in (0, CFG["epochs"]):
                line[name]["read_n"] = {
                    str(n): probe(
                        x[:n], h, {k: v[:n] for k, v in y.items()}, t, w, full=False
                    )[0]["all"]
                    for n in (2048, 6144)
                }
        out[str(epoch)] = line
    save(folder / "curves.json", out)
    return out
