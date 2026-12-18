"""All neural operations use manufactured OHLC only."""

import copy
import hashlib
import json
import sys
import time
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from .artificial import tape, clean, select, challenge, transfer
from .lattice import encode, pack, unpack
from .codec import Model, tasks

CFG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/plan.json").read_text()
)


def digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def prices(x):
    r, b, up, down = x.double().unbind(-1)
    c = r.cumsum(1)
    o = c + b
    return torch.stack(
        [o, torch.maximum(o, c) + up, torch.minimum(o, c) - down, c], -1
    ).numpy()


def code(x, m=None):
    return torch.from_numpy(encode(prices(x), None if m is None else m.numpy())).float()


def batches(seed):
    n = CFG["batch"]
    for start in range(0, CFG["steps"], 32):
        xs, ms = [], []
        for i in range(start, start + 32):
            xs.append(tape(n, seed * 10000 + i))
            ms.append(select(n, 320802 + i))
        v = torch.cat(xs)
        x, old = clean(v[:, 1:513]), clean(v[:, :512])
        m = torch.cat(ms)
        full = torch.ones_like(m)
        obs = torch.cat([full, full, m, ~m])
        q = code(torch.cat([x, old, x, x]), obs).reshape(4, 32, n, 512, 4)
        for i in range(32):
            g = slice(i * n, (i + 1) * n)
            yield q[:, i].reshape(4 * n, 512, 4).contiguous(), x[g], old[g], m[g]


def storage(model, q):
    # New grouping on the inverse checks numerical independence of the batch.
    w = model(q)
    assert torch.equal(w, w.round()) and w.abs().max() <= 2048
    buf = pack(w.numpy().astype(np.int16).reshape(-1, 512, 4))
    z = torch.from_numpy(unpack(buf)).float().flatten(1)
    inv = torch.cat([model.recover(t) for t in z.split(11)])
    assert torch.equal(inv, q) and torch.equal(z, w)
    return z


def margin(x):
    a, b, c = x.flatten(1).chunk(3)
    return F.cosine_similarity(a, b) - F.cosine_similarity(a, c)


def turning(r):
    a, b = r[:, 1:-1], r[:, 2:]
    return ((a * b < 0) & (a.abs() > 0.25) & (b.abs() > 0.25)) * a.sign()


def ratios(x, base):
    return x.sum(1) / base.sum(1).clamp_min(1)


def evaluation_data():
    n = CFG["trials"]
    samples = {}
    for i, k in enumerate(("trend", "power", "transfer")):
        data = transfer(n) if k == "transfer" else challenge(n, 619320 + i, k)
        x = torch.cat(data)
        samples[k] = (x, code(x))
    paths = tape(n, 86140)
    x = torch.cat([clean(paths[:, i : i + 512]) for i in range(8)])
    samples["history"] = (x, code(x))
    past = clean(paths[:, :512])
    mask = select(n, 7629)
    samples["blank"] = (mask, code(past, mask))
    return samples


@torch.no_grad()
def evaluate(model, samples, step):
    final = step == CFG["steps"]
    n = CFG["trials"] if final else 64
    model.eval()
    result = {}
    for name in ["trend", "power", "transfer"]:
        x, q = samples[name]
        collected = []
        for g in range(0, n, 16):

            def get(t):
                return torch.cat([v[g : g + 16] for v in t.chunk(3)])

            a, b = get(x), get(q)
            z = storage(model, b)
            r = a[:, :, 0].reshape(len(a), 8, 64)
            stat = r.mean(-1) if name == "trend" else r.square().mean(-1).sqrt()
            stat = stat - stat.mean(1, keepdim=True)
            collected.append(torch.stack([margin(v) for v in (z, b, a, stat)], 1))
        for key, item in zip(("z", "neutral", "raw", "rule"), torch.cat(collected).T):
            result[name + "_" + key] = (item > 0).float() + 0.5 * (item == 0)
            result[name + "_margin_" + key] = item
    x, q = samples["history"]
    nshift = 8 if final else 2
    traces = []
    for g in range(0, n, 16):
        obs = []
        for t in range(nshift):
            a = x.chunk(8)[t][g : g + 16]
            z = storage(model, q.chunk(8)[t][g : g + 16])
            y = model.simple(z)
            true = turning(a[:, :, 0])
            pred = turning(y[:, :, 0])
            right = (true == pred) & (true != 0)
            if t == 0:
                prev = z
                old = a
                valid = true[:, 7:].clone()
                stable = right[:, 7:].clone()
                flat = (a[:, 1:-1, 0] == 0) | (a[:, 2:, 0] == 0)
                mask, mq = samples["blank"]
                holes = ~mask[g : g + 16]
                obs = model.distribution(storage(model, mq[g : g + 16]))

                def metric(est):
                    diff = a[:, :, 0, None] - est
                    return (
                        (
                            diff * (a.new_tensor([0.1, 0.5, 0.9]) - (diff < 0).float())
                        ).mean(-1)
                        * holes
                    ).sum(1) / holes.sum(1)

                out = dict(
                    hold_pinball=metric(obs),
                    hold_constant=metric(a.new_tensor([-1.4, 0.0, 1.4])),
                    hold_zero=metric(a.new_zeros(3)),
                    zero_mse=a.square().mean((1, 2)),
                    mse=(y - a).square().mean((1, 2)),
                    recall=ratios(right, true != 0),
                    precision=ratios(right, pred != 0),
                    false=ratios((pred != 0) & (true == 0), true == 0),
                    flat=ratios((pred != 0) & flat, flat),
                    path_mse=(y[:, :, 0] - a[:, :, 0]).cumsum(1).square().mean(1),
                    zero_path=a[:, :, 0].cumsum(1).square().mean(1),
                    invalid=(y[:, :, 2:] < 0).any(2).float().mean(1),
                )
            else:
                assert torch.equal(valid, true[:, 7 - t : 510 - t])
                stable &= right[:, 7 - t : 510 - t]
                if t == 1:
                    d = model.edge(z - prev)
                    target = torch.cat([old[:, 0], a[:, -1]], 1)
                    out["delta_mse"] = (d - target).square().mean(1)
                    out["delta_zero"] = target.square().mean(1)
        if final:
            out["stable"] = ratios(stable, valid != 0)
        traces.append(out)
    result.update({k: torch.cat([s[k] for s in traces]) for k in traces[0]})
    assert all(torch.isfinite(t).all() for t in result.values())
    return {k: float(t.mean()) for k, t in result.items()}, {
        k: t.numpy() for k, t in result.items()
    }


def profile(model, batch, sep, w):
    items = tasks(model, *batch, sep)
    targets = list(model.f.parameters()) + list(model.g.parameters())
    grads = []
    for loss, weight in zip(items, w):
        gs = torch.autograd.grad(loss * weight, targets, retain_graph=True)
        grads.append(torch.cat([g.flatten() for g in gs]))
    a = torch.stack(grads)
    return dict(
        norm=a.norm(dim=-1).tolist(),
        cosine=(F.normalize(a) @ F.normalize(a).T).tolist(),
    )


def fit(folder, samples, seed):
    torch.manual_seed(seed)
    first = Model()
    nets = [first, copy.deepcopy(first)]
    state = [
        dict(
            seed=seed,
            arm=a,
            initial=digest(net),
            params=sum(x.numel() for x in net.parameters()),
            seconds=0.0,
            curve={},
            gradient={},
        )
        for a, net in enumerate(nets)
    ]
    opts = [torch.optim.AdamW(net.parameters(), lr=CFG["lr"]) for net in nets]
    w = torch.tensor(CFG["weights"])
    data = {}
    stream = hashlib.sha256()
    batches_it = batches(seed)
    for step in range(CFG["steps"] + 1):
        if step:
            b = next(batches_it)
            for a in b:
                stream.update(a.numpy().tobytes())
        for j, (model, opt) in enumerate(zip(nets, opts)):
            if step:
                t = time.perf_counter()
                model.train()
                opt.zero_grad(set_to_none=True)
                parts = tasks(model, *b, bool(j))
                (parts @ w).backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                state[j]["seconds"] += time.perf_counter() - t
                data.setdefault(f"loss_{j}", []).append(
                    parts.detach().tolist() + [float(norm)]
                )
            if step in CFG["monitor"]:
                if step:
                    state[j]["gradient"][step] = profile(model, b, bool(j), w)
                mean, rows = evaluate(model, samples, step)
                state[j]["curve"][step] = mean
                if step in [0, CFG["steps"]]:
                    data.update({f"{j}_{step}_{k}": v for k, v in rows.items()})
                print(
                    seed,
                    j,
                    step,
                    [
                        round(mean[k], 4)
                        for k in (
                            "trend_z",
                            "power_z",
                            "transfer_z",
                            "recall",
                            "false",
                            "mse",
                        )
                    ],
                    flush=True,
                )
    assert (
        state[0]["initial"] == state[1]["initial"]
        and state[0]["curve"][0] == state[1]["curve"][0]
    )
    for j, (model, opt) in enumerate(zip(nets, opts)):
        path = folder / f"seed-{seed}-{j}.pt"
        torch.save(dict(net=model.state_dict(), opt=opt.state_dict()), path)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        restored = Model()
        restored.load_state_dict(saved["net"])
        assert digest(restored) == digest(model)
        with torch.no_grad():
            z = storage(model, b[0])
            assert torch.equal(restored.recover(z), b[0])
            assert torch.equal(restored(b[0]), z)
        state[j].update(
            stream=stream.hexdigest(),
            final=digest(model),
            saved=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    np.savez_compressed(folder / f"seed-{seed}.npz", **data)
    (folder / f"seed-{seed}.json").write_text(
        json.dumps(state, allow_nan=False, indent=2) + "\n"
    )


def run(folder):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    folder.mkdir(exist_ok=False, parents=True)
    samples = evaluation_data()
    for seed in CFG["seeds"]:
        fit(folder, samples, seed)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
