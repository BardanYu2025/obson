import hashlib
import io
import math
import sys
import tarfile
import time
from pathlib import Path

import torch

from .identity import CFG, ROOT, emit, read, sha, verify
from .net import State
from .data import stream, walk, loose, scenes
from .readout import calibrate
from .check import encode, evaluate, judge
from .update import Writer, losses


def digest(m):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in m.parameters())
    ).hexdigest()


def parent(source, arm, seed):
    # No code imported from the parent archive. Only the two J CPU synthetic checkpoints allowed.
    ref = read(ROOT / "configs/weights.json")
    assert (
        arm in CFG["arms"]
        and seed in CFG["seeds"]
        and sha(source) == ref["archive_sha"]
    )
    key = f"runs/{arm}-{seed}.pt"
    with tarfile.open(source, "r:gz") as f:
        data = f.extractfile(key).read()
    assert hashlib.sha256(data).hexdigest() == ref["files"][key]
    s = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    assert (s["release"], s["seed"], s["arm"], s["step"]) == (
        ref["commit"],
        seed,
        arm,
        3072,
    )
    m = State(arm)
    m.load_state_dict(s["model"])
    return m.eval().requires_grad_(False)


def train(ms, opt, bank, w):
    steps = CFG["steps"]
    g = stream(CFG["draw"])
    b = CFG["batch"]
    epoch = CFG["bank"] // b
    assert steps % epoch == 0
    history = {}
    audit = {}
    sums = torch.zeros(len(ms), 3, dtype=torch.float64)
    exposure = hashlib.sha256()
    for i in range(steps):
        if i % epoch == 0:
            order = torch.randperm(CFG["bank"], generator=g).reshape(epoch, b)
        ids = order[i % epoch]
        exposure.update(ids.numpy().tobytes())
        sample = [v[ids] for v in bank]
        lr = (
            CFG["end"]
            + (CFG["lr"] - CFG["end"]) * (1 + math.cos(math.pi * i / (steps - 1))) / 2
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for j, m in enumerate(ms.values()):
            p, q = losses(m, w, *sample)
            if i in (0, steps // 2, steps - 1):
                a, bg = [
                    torch.cat(
                        [
                            v.flatten()
                            for v in torch.autograd.grad(
                                loss, list(m.parameters()), retain_graph=True
                            )
                        ]
                    )
                    for loss in [p, q]
                ]
                audit.setdefault(str(i + 1), {})[m.mode] = [
                    float(a.norm()),
                    float(bg.norm()),
                    float(torch.nn.functional.cosine_similarity(a, bg, dim=0)),
                ]
            main_loss = p.detach() if m.mode.endswith("_detach") else p
            (main_loss + q).backward()
            grad = torch.nn.utils.clip_grad_norm_(
                m.parameters(), 1.0, error_if_nonfinite=True
            )
            sums[j] += torch.tensor([float(p.detach()), float(q.detach()), float(grad)])
        opt.step()
        if (i + 1) % epoch == 0:
            history[str(i + 1)] = dict(zip(ms.keys(), (sums / epoch).tolist()))
            sums.zero_()
    return dict(order=exposure.hexdigest(), history=history, audit=audit)


def run(path, seed, replay):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    release = verify()
    p = parent(path, "J", seed)
    parent_hash = digest(p)
    ms = {}
    for k in CFG["methods"]:
        torch.manual_seed(seed)
        ms[k] = Writer(k)
    init = digest(ms["ordinary"])
    assert all(digest(m) == init for m in ms.values())
    opt = torch.optim.AdamW(
        [v for m in ms.values() for v in m.parameters()], weight_decay=0
    )
    dest = ROOT / "runs" / f"update-{seed}.pt"
    dest.parent.mkdir(exist_ok=True)
    if not replay:
        g = stream(CFG["fit"])
        n = CFG["calibration"] // 2
        cal = torch.cat([walk(g, n, 512), loose(g, n, 512)])
        w = calibrate(encode(p, cal), cal)
        x, r, mask, _ = scenes(stream(CFG["train"]), CFG["bank"], 128, "train")
        bank = (x, encode(p, x), encode(p, r), mask)
        tape = hashlib.sha256(
            b"".join(t.numpy().tobytes() for t in (x, r, mask))
        ).hexdigest()
        print(seed, "synthetic observations locked", tape, flush=True)
        history = train(ms, opt, bank, w)
        print(seed, "end of updates", history["history"][str(CFG["steps"])], flush=True)
        stats, coefs = evaluate(p, ms, w, seed)
        assert parent_hash == digest(p)
        with dest.open("xb") as f:
            torch.save(
                dict(
                    ms={k: q.state_dict() for k, q in ms.items()},
                    opt=opt.state_dict(),
                    coefs=coefs,
                    w=w,
                    seed=seed,
                    release=release,
                    parent=parent_hash,
                ),
                f,
            )
        out = dict(
            release=release,
            seed=seed,
            parent=parent_hash,
            init=init,
            tape=tape,
            sha=sha(dest),
            parameters=sum(v.numel() for v in ms["cross"].parameters()),
            history=history,
            stats=stats,
            checks=judge(stats),
            seconds=time.monotonic() - start,
        )
        emit(f"pair-{seed}.json", out)
        print(seed, out["checks"], round(out["seconds"], 1), flush=True)
    else:
        r = read(ROOT / "reports" / "20261224_cpu" / f"pair-{seed}.json")
        assert r["sha"] == sha(dest)
        state = torch.load(dest, weights_only=True, map_location="cpu")
        assert (state["release"], state["seed"], state["parent"]) == (
            release,
            seed,
            parent_hash,
        )
        for k, q in ms.items():
            q.load_state_dict(state["ms"][k])
        opt.load_state_dict(state["opt"])
        assert len(opt.state) == sum(len(list(m.parameters())) for m in ms.values())
        assert all(int(s["step"]) == CFG["steps"] for s in opt.state.values())
        stats, coefs = evaluate(p, ms, state["w"], seed)
        assert all(torch.equal(v, state["coefs"][k]) for k, v in coefs.items())
        assert r["stats"] == stats and r["checks"] == judge(stats)
        emit(f"replay-{seed}.json", dict(sha=r["sha"], release=release, restored=True))
        print(seed, "replayed", flush=True)


if __name__ == "__main__":
    assert sys.argv[3] in ("run", "replay")
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "replay")
