"""Synthetic-only, paired shared stream. No access to market weights or observations."""

import copy
import hashlib
import json
import sys
import time
from pathlib import Path
import torch
import numpy as np
from .codec import Model
from .data import digest, batches, CFG
from .objective import groups, profile, losses
from .evaluation import evaluate, synthetic
from .check import apply


def train_one(net, opt, arm, b, w):
    net.train()
    opt.zero_grad(set_to_none=True)
    a = losses(net, b, arm)
    (a @ w).backward()
    norms = [
        float(torch.nn.utils.clip_grad_norm_(g, 1.0, error_if_nonfinite=True))
        for g in groups(net)
    ]
    opt.step()
    return a.detach().tolist() + norms


def fit(folder, data, seed):
    torch.manual_seed(seed)
    init = Model()
    nets = [copy.deepcopy(init) for _ in CFG["arms"]]
    opts = [torch.optim.AdamW(m.parameters(), lr=CFG["lr"]) for m in nets]
    states = [
        dict(arm=k, initial=digest(m), curve={}, gradient={}, seconds=0.0, steps=0)
        for k, m in zip(CFG["arms"], nets)
    ]
    assert len({s["initial"] for s in states}) == 1
    w = torch.tensor(CFG["weights"])
    stream = hashlib.sha256()
    it = batches(seed)
    details = {}
    curve0, rows0 = evaluate(init, data, True)
    details.update({"initial_" + k: v for k, v in rows0.items()})
    for i in range(1, CFG["steps"] + 1):
        b = next(it)
        for a in b[:-1]:
            stream.update(a.numpy().tobytes())
        stream.update(bytes([b[-1]]))
        for j, (net, opt, s) in enumerate(zip(nets, opts, states)):
            arm = s["arm"]
            s["curve"][0] = curve0
            t = time.perf_counter()
            row = train_one(net, opt, j, b, w)
            s["seconds"] += time.perf_counter() - t
            s["steps"] += 1
            details.setdefault(arm + "_train", []).append(row)
            if i in CFG["monitor"]:
                s["gradient"][i] = profile(net, b, j, w)
                final = i == CFG["steps"]
                mean, rows = evaluate(net, data, final)
                s["curve"][i] = mean
                print(
                    seed,
                    i,
                    arm,
                    [
                        round(mean[k], 4)
                        for k in (
                            "cos_signed",
                            "cos_vol",
                            "linear_signed",
                            "linear_vol",
                            "hidden",
                            "trend",
                            "power",
                        )
                    ],
                    flush=True,
                )
                if final:
                    details.update({arm + "_" + k: v for k, v in rows.items()})
    assert next(it, None) is None
    for j, (net, opt, s) in enumerate(zip(nets, opts, states)):
        f = folder / f"{seed}-{s['arm']}.pt"
        torch.save(
            dict(
                net=net.state_dict(),
                optimizer=opt.state_dict(),
                step=s["steps"],
                seed=seed,
            ),
            f,
        )
        check = torch.load(f, weights_only=True, map_location="cpu")
        fresh = Model()
        fresh.load_state_dict(check["net"])
        o = torch.optim.AdamW(fresh.parameters(), lr=CFG["lr"])
        o.load_state_dict(check["optimizer"])
        assert digest(fresh) == digest(net)
        q = b[0].numpy()
        assert np.array_equal(apply(net, q), apply(fresh, q, True))
        s.update(
            final=digest(net),
            saved=hashlib.sha256(f.read_bytes()).hexdigest(),
            stream=stream.hexdigest(),
            trunk=sum(v.numel() for v in groups(net)[0]),
            params=sum(v.numel() for v in net.parameters()),
        )
        # Replay a separate canary from a copy, leaving the recorded endpoint untouched.
        shadow, shadow_opt = copy.deepcopy((net, opt))
        assert train_one(shadow, shadow_opt, j, b, w) == train_one(fresh, o, j, b, w)
        assert digest(shadow) == digest(fresh)
    np.savez_compressed(folder / f"seed-{seed}.npz", **details)
    (folder / f"seed-{seed}.json").write_text(
        json.dumps(states, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=False)
    d = synthetic()
    for seed in CFG["seeds"]:
        fit(folder, d, seed)
