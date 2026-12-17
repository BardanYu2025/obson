"""One evaluation on the locked development panel. Never ranks checkpoints."""

import numpy as np
import torch
from .identity import atomic, CFG, save
from .questions import fields, rv, TURN
from .readout import questions, fixed, score_model, encode, pieces, event
from .statistics import metrics
from .train import Trial, fingerprint, ARMS


def archive(path, arrays):
    with atomic(path) as tmp, tmp.open("wb") as file:
        np.savez(file, **arrays)


def columns(folder, name, table):
    for k, x in table.items():
        if not np.isfinite(x).all():
            raise ValueError(f"non-finite {name} {k}")
    archive(folder / (name + ".npz"), table)


def fixed_scores(bars, p, folder):
    truth = questions(bars, p)
    columns(folder, "truth", truth)
    print("Scoring fixed price projections and full return controls", flush=True)
    scores = {}
    for label, table in fixed(bars, p).items():
        if label == "close512":
            for name in ("turn", "pair", "pulse"):
                value = event(table[name])
                answer = truth[name]
                ref = answer[:, None, :] if name == "turn" else answer[:, :, None]
                if not np.all(value == ref):
                    raise ValueError(f"full return oracle failed for {name}")
        columns(folder, label, table)
        scores[label] = metrics(table, truth, p)
    save(folder / "fixed.json", scores)
    return scores, truth


def evaluate(t, bars, p, truth, folder):
    if t.i != CFG["steps"]:
        raise ValueError("not terminal")
    out = {}
    log = {}
    for mark in ("zero", ""):
        trial = Trial(t.seed, t.device) if mark else t
        if trial.init != t.init:
            raise ValueError("baseline seed")
        for arm in ARMS:

            def msg(key):
                print("Development", t.seed, mark + arm, key, flush=True)

            net = trial.models[arm]
            net.eval()
            tables, shared = score_model(
                net, trial.bases[arm], arm == "B", bars, p, msg
            )
            log[mark + arm] = fingerprint(net)
            columns(folder, f"{t.seed}-{mark}{arm}-readers", shared)
            for tag, data in tables.items():
                storage, method = tag.split("_")
                key = mark + ("C" if storage == "pca" else arm) + "_" + method
                out[key] = metrics(data, truth, p)
                columns(folder, f"{t.seed}-{key}", data)
            del tables, data, shared
        del trial
    save(folder / f"score-{t.seed}.json", dict(scores=out, weights=log))
    return out


@torch.no_grad()
def replay(t, x):
    out = {}
    for k in ARMS:
        net = t.models[k]
        basis = t.bases[k]
        z = encode(net, basis, x)
        y = net.decode(torch.tensor(z, device=t.device) @ basis.T)
        out[k] = [torch.tensor(z), y.cpu()]
    return out


@torch.no_grad()
def watch(t, p, bars):
    # Training-only progress. Never used to choose weights.
    rows = p["fit"]
    z = {}
    for k in ARMS:
        net = t.models[k]
        basis = t.bases[k]
        reads = []
        for w in pieces(rows):
            x = fields(bars, p, w)
            code = encode(net, basis, x)
            value = (
                net.decode(torch.tensor(code, device=t.device) @ basis.T).cpu().numpy()
            )
            r, v = rv(x)
            y = value[..., 0]
            yv = abs(y - value[..., 1]) + value[..., 2] + value[..., 3]
            seq = event(np.stack((r[:, TURN], r[:, TURN + 1]), -1))
            pred = event(np.stack((y[:, TURN], y[:, TURN + 1]), -1))
            reads.append(
                np.column_stack(
                    [abs(y - r).mean(1), abs(yv - v).mean(1), (seq == pred).mean(1)]
                )
            )
        z[k] = np.concatenate(reads).mean(0).tolist()
    t.history.append(dict(step=t.i, train_mae_return_range_turn_agreement=z))
    print("Training-only monitor", t.seed, t.i, z, flush=True)


@torch.no_grad()
def audit_stream(t, x):
    # New windows never inherit their first gap, including at the dyadic seam.
    for k in ARMS:
        net = t.models[k]
        basis = t.bases[k]
        stream = encode(net, basis, x, True)
        for i in (0, 1, 31, 32, 63, 64):
            w = x[:, i : i + 512].copy()
            w[:, 0, 0] = 0
            direct = encode(net, basis, w)
            np.testing.assert_allclose(stream[:, i], direct, rtol=2e-4, atol=5e-5)
        altered = x.copy()
        altered[:, 512:] += 20
        altered[:, 0, 0] += 77
        np.testing.assert_array_equal(
            encode(net, basis, altered, True)[:, 0], stream[:, 0]
        )
        data = torch.tensor(x[:, :512], device=t.device, dtype=torch.float32)
        mask = torch.ones_like(data[..., 0], dtype=torch.bool)
        mask[:, 64:69] = False
        hidden = data.clone()
        hidden[:, 64:69] = 21
        hidden[:, 69, 0] = 21
        torch.testing.assert_close(
            net.encoder(data, mask), net.encoder(hidden, mask), atol=0, rtol=0
        )
