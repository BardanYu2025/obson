"""Only generated prices can be passed to the CPU training screen."""

from pathlib import Path
import copy
import json
import sys
import hashlib
import numpy as np
import torch
from .attention import Memory
from .train import update
from .data import CFG, batches, digest
from .exam import data, exam


def evaluate(nets, step, folder, sets):
    for k, net in nets.items():
        mode = CFG["arms"][k][0]
        out = exam(net, mode, sets)
        np.savez(folder / f"{k}-{step}.npz", **out)
        print(
            folder.name,
            k,
            step,
            {
                a: round(out[a].mean(), 4)
                for a in (
                    "role",
                    "order",
                    "extrema_order",
                    "isolated_wick",
                    "delta_mse",
                    "path_mse",
                )
            },
            flush=True,
        )


def fit(seed, dst, sets):
    folder = dst / str(seed)
    folder.mkdir()
    torch.manual_seed(seed)
    base = Memory()
    nets = {k: copy.deepcopy(base) for k in CFG["arms"]}
    assert len(set(map(digest, nets.values()))) == 1
    opts = {
        k: torch.optim.AdamW(net.parameters(), lr=CFG["lr"]) for k, net in nets.items()
    }
    logs = {k: [] for k in nets}
    audits = {k: [] for k in nets}
    start = digest(base)
    identity = hashlib.sha256()
    evaluate(nets, 0, folder, sets)
    for i, batch in enumerate(batches(seed), 1):
        for item in batch:
            identity.update(item.numpy().tobytes())
        inspect = i in (1, CFG["steps"] // 2, CFG["steps"])
        for k, net in nets.items():
            row, a = update(net, opts[k], batch, CFG["arms"][k], inspect)
            logs[k].append(row)
            if inspect:
                assert (a[3] > 0) == CFG["arms"][k][1]
                audits[k].append(a)
        if i == 1:
            for k in ("T", "G"):
                assert logs[k + "0"][0][:5] == logs[k + "1"][0][:5]
        if i in (CFG["steps"] // 2, CFG["steps"]):
            evaluate(nets, i, folder, sets)
    np.savez_compressed(folder / "train.npz", **logs)
    for k, net in nets.items():
        target = folder / f"{k}.pt"
        torch.save((net.state_dict(), opts[k].state_dict()), target)
        model, optimizer = torch.load(target, map_location="cpu", weights_only=True)
        restored = Memory()
        restored.load_state_dict(model)
        assert digest(restored) == digest(net)
        opt = torch.optim.AdamW(restored.parameters(), lr=CFG["lr"])
        opt.load_state_dict(optimizer)
        update(restored, opt, batch, CFG["arms"][k])
        update(net, opts[k], batch, CFG["arms"][k])
        assert digest(restored) == digest(net)
    return dict(initial=start, stream=identity.hexdigest(), audit=audits, restore=True)


def bound(x):
    # Across generated families only. Four siblings and both mirror tests are inseparable.
    return [
        float(x.mean()),
        float(x.mean() - 2.576 * x.std(ddof=1) / np.sqrt(len(x))),
        float(x.mean() + 2.576 * x.std(ddof=1) / np.sqrt(len(x))),
    ]


def run(dst):
    dst.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sets = data()
    raw = exam(None, False, sets)
    np.savez(dst / "fixed.npz", **raw)
    report = dict(
        fixed={k: v.mean() for k, v in raw.items()},
        parameters=sum(p.numel() for p in Memory().parameters()),
    )
    for seed in CFG["seeds"]:
        info = fit(seed, dst, sets)
        scores = {}
        for name in CFG["arms"]:
            for step in (0, CFG["steps"] // 2, CFG["steps"]):
                key = f"{name}-{step}"
                scores[key] = dict(np.load(dst / str(seed) / (key + ".npz")))
        info["summary"] = {
            k: {u: float(v.mean()) for u, v in o.items()} for k, o in scores.items()
        }
        info["paired"] = {}
        final = CFG["steps"]
        g = scores[f"G1-{final}"]
        for field in [
            "role",
            "order",
            "extrema_order",
            "delta_role",
            "first_half_higher",
            "more_volatile",
            "isolated_wick",
            "up",
            "down",
        ]:
            info["paired"][field] = {"absolute": bound(g[field])}
            for name in ("G1-0", f"G0-{final}", f"T1-{final}", f"T0-{final}", "fixed"):
                other = raw if name == "fixed" else scores[name]
                info["paired"][field][name] = bound(g[field] - other[field])
        info["example"] = g["example_differences"].tolist()
        info["last_losses"] = {
            k: np.load(dst / str(seed) / "train.npz")[k][-64:, :5].mean(0).tolist()
            for k in CFG["arms"]
        }
        report[str(seed)] = info
    (dst / "summary.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
