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
from .data import material, stream, walk, loose
from .checks import encode, evaluate, judge, simple
from .store import Model, target
from .readout import calibrate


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


def train(ms, opt, x, z, w):
    steps = CFG["steps"]
    b = CFG["batch"]
    epoch = len(x) // b
    g = stream(CFG["draw"])
    exposure = hashlib.sha256()
    assert steps % epoch == 0 and b * epoch == len(x)
    sums = torch.zeros(len(ms), 4, dtype=torch.float64)
    traces = {}
    for i in range(steps):
        if i % epoch == 0:
            order = torch.randperm(len(x), generator=g).reshape(epoch, b)
        idx = order[i % epoch]
        exposure.update(idx.numpy().tobytes())
        opt.param_groups[0]["lr"] = (
            CFG["end"]
            + (CFG["lr"] - CFG["end"]) * (1 + math.cos(math.pi * i / (steps - 1))) / 2
        )
        opt.zero_grad(set_to_none=True)
        for j, (k, m) in enumerate(ms.items()):
            loss = m.loss(z[idx], x[idx], w)
            loss.backward()

            def norm(module):
                return math.sqrt(
                    sum(
                        float(p.grad.square().sum())
                        for p in module.parameters()
                        if p.grad is not None
                    )
                )

            u, v = norm(m.writer), norm(m.reader)
            assert (k == "fixed") == (u == 0.0)
            total = torch.nn.utils.clip_grad_norm_(
                m.parameters(), 1.0, error_if_nonfinite=True
            )
            sums[j] += torch.tensor([float(loss.detach()), u, v, float(total)])
        opt.step()
        if (i + 1) % epoch == 0:
            traces[str(i + 1)] = dict(zip(ms, (sums / epoch).tolist()))
            sums.zero_()
    return dict(trace=traces, order=exposure.hexdigest())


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
        ms[k] = Model(k)
    init = digest(ms["learn"])
    assert all(digest(m) == init for m in ms.values())
    init_writer = digest(ms["fixed"].writer)
    opt = torch.optim.AdamW(
        [v for m in ms.values() for v in m.parameters()], weight_decay=0
    )
    dest = ROOT / "runs" / f"memory-{seed}.pt"
    dest.parent.mkdir(exist_ok=True)
    if not replay:
        g = stream(CFG["fit"])
        n = CFG["calibration"] // 2
        cal = torch.cat([walk(g, n, 512), loose(g, n, 512)])
        w = calibrate(encode(p, cal), cal)
        x, _, _ = material(CFG["train"], CFG["bank"], 128, "unit")
        z = encode(p, x)
        f = simple(x)
        beta = float((f * target(x)).sum() / f.square().sum())
        tape = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        print(seed, "artificial tape", tape, flush=True)
        hist = train(ms, opt, x, z, w)
        assert digest(ms["fixed"].writer) == init_writer
        print(seed, hist["trace"][str(CFG["steps"])], flush=True)
        stats, coefs = evaluate(p, ms, w, beta)
        assert parent_hash == digest(p)
        with dest.open("xb") as f:
            torch.save(
                dict(
                    ms={k: q.state_dict() for k, q in ms.items()},
                    opt=opt.state_dict(),
                    coefs=coefs,
                    beta=beta,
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
            parameters={
                k: sum(p.numel() for p in m.parameters())
                for k, m in ms["learn"].named_children()
            },
            history=hist,
            beta=beta,
            init_writer=init_writer,
            writers={k: digest(m.writer) for k, m in ms.items()},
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
        assert len(opt.state) == sum(
            len(list(m.parameters())) for m in ms.values()
        ) - len(list(ms["fixed"].writer.parameters()))
        assert all(int(s["step"]) == CFG["steps"] for s in opt.state.values())
        stats, coefs = evaluate(p, ms, state["w"], state["beta"])
        assert all(torch.equal(v, state["coefs"][k]) for k, v in coefs.items())
        assert r["stats"] == stats and r["checks"] == judge(stats)
        emit(f"replay-{seed}.json", dict(sha=r["sha"], release=release, restored=True))
        print(seed, "replayed", flush=True)


if __name__ == "__main__":
    assert sys.argv[3] in ("run", "replay")
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "replay")
