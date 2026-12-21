"""Paired synthetic-only CPU screen and restoration. Never loads market observations."""

import copy
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from .model import Model
from .task import loss
from .batch import digest, CFG, batches
from .evaluate import evaluate, sample


def train(net, opt, batch, j, inspect=False):
    opt.zero_grad(set_to_none=True)
    terms = loss(net, batch, j)
    parts = net.parts()
    audit = []
    if inspect:
        for term in terms.unbind():
            gs = torch.autograd.grad(
                term, parts[0], retain_graph=True, allow_unused=True
            )
            audit.append(
                sum(float(g.square().sum()) for g in gs if g is not None) ** 0.5
            )
    (terms @ terms.new_tensor(CFG["weights"])).backward()
    n = [
        float(torch.nn.utils.clip_grad_norm_(g, 1.0, error_if_nonfinite=True))
        for g in parts
    ]
    opt.step()
    return terms.detach().tolist() + n, audit


def report(z):
    row = {k: v.mean() for k, v in z.items()}
    if "turns" in row:
        row.update(
            recall=row["hits"] / row["turns"],
            fp=row["false"] / row["noturn"],
            max_bytes=float(z["bytes"].max()),
        )
    return row


def fit(seed, dst, data):
    torch.manual_seed(seed)
    init = Model()
    nets = [copy.deepcopy(init) for _ in CFG["arms"]]
    opts = [torch.optim.AdamW(model.parameters(), lr=CFG["lr"]) for model in nets]
    assert len(set(map(digest, nets))) == 1
    log = [
        dict(
            arm=k, seed=seed, start=digest(init), steps=0, curve={}, audit={}, seconds=0
        )
        for k in CFG["arms"]
    ]
    arrays = {}

    def record(key, z):
        arrays.update({key + "_" + k: v for k, v in z.items()})

    r = evaluate(init, data, True)
    record("init", r)
    for entry in log:
        entry["curve"][0] = report(r)
    stream = hashlib.sha256()
    for i, b in enumerate(batches(seed), 1):
        for t in b[:-1]:
            stream.update(t.numpy().tobytes())
        stream.update(bytes([b[-1]]))
        test = i in CFG["monitor"]
        final = i == CFG["steps"]
        for j, (net, opt, entry) in enumerate(zip(nets, opts, log)):
            start = time.monotonic()
            row, grads = train(net, opt, b, j, test)
            entry["seconds"] += time.monotonic() - start
            entry["steps"] += 1
            key = entry["arm"]
            arrays.setdefault(key + "_trace", []).append(row)
            if test:
                entry["audit"][i] = grads
                results = evaluate(net, data, final)
                entry["curve"][i] = report(results)
                print(seed, i, key, entry["curve"][i], flush=True)
                if final:
                    record(key, results)
    for j, (net, opt, entry) in enumerate(zip(nets, opts, log)):
        assert entry["steps"] == CFG["steps"]
        path = dst / f"{seed}-{entry['arm']}.pt"
        torch.save(
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                step=i,
                seed=seed,
                stream=stream.hexdigest(),
            ),
            path,
        )
        ck = torch.load(path, weights_only=True, map_location="cpu")
        model = Model()
        model.load_state_dict(ck["net"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"])
        optimizer.load_state_dict(ck["opt"])
        assert torch.equal(model(b[0]), net(b[0])) and digest(model) == digest(net)
        copy_net, copy_opt = copy.deepcopy((net, opt))
        assert train(copy_net, copy_opt, b, j) == train(model, optimizer, b, j)
        assert digest(copy_net) == digest(model)
        entry.update(
            stream=stream.hexdigest(),
            params=sum(p.numel() for p in net.parameters()),
            trunk=sum(p.numel() for p in net.parts()[0]),
            end=digest(net),
            archive=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    np.savez_compressed(dst / f"seed-{seed}.npz", **arrays)
    (dst / f"seed-{seed}.json").write_text(
        json.dumps(log, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=False)
    samples = sample(CFG["test"])
    for seed in CFG["seeds"]:
        fit(seed, dest, samples)
