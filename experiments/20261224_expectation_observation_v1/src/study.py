import copy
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
from .price import avg, price
from .scenes import candles, loose, stream, walk, sample, panel
from .write import calibrate, decode, quote, store, observe
from .moments import centroid, Reader, objective, views, mechanical


def digest(m):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in m.parameters())
    ).hexdigest()


def parent(source, arm, seed):
    # No code imported from the parent archive. Only four known CPU synthetic checkpoints allowed.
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


def models(seed):
    torch.manual_seed(seed)
    base = Reader()
    return dict(
        single=base,
        joint=copy.deepcopy(base),
        initial=copy.deepcopy(base).requires_grad_(False),
    )


def optimizer(ms):
    return torch.optim.AdamW(
        [p for k in ("joint", "single") for p in ms[k].parameters()],
        lr=CFG["lr"],
        weight_decay=0.0,
    )


def update(ms, opt, c, step):
    opt.zero_grad(set_to_none=True)
    lr = (
        CFG["end"]
        + (CFG["lr"] - CFG["end"])
        * (1 + math.cos(math.pi * (step - 1) / (CFG["steps"] - 1)))
        / 2
    )
    opt.param_groups[0]["lr"] = lr
    values = {}
    for arm in ("single", "joint"):
        loss, g = objective(ms[arm](c), c, arm == "joint")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            ms[arm].parameters(), 1.0, error_if_nonfinite=True
        )
        values[arm] = g.tolist() + [float(norm)]
    opt.step()
    return values


def train(ms, opt):
    g = stream(CFG["train"])
    exposure = hashlib.sha256()
    trace = {}
    for step in range(1, CFG["steps"] + 1):
        x, _ = sample(g, CFG["batch"])
        c = views(x)
        exposure.update(c.numpy().tobytes())
        values = update(ms, opt, c, step)
        if step == 1 or step % 128 == 0:
            trace[str(step)] = values
    return dict(exposure=exposure.hexdigest(), trace=trace)


@torch.no_grad()
def encode(m, x):
    return torch.cat([m.encode(q) for q in x.split(CFG["evaluation_batch"])])


@torch.no_grad()
def write_check(m, w, ms, x):
    c = views(x)
    marks = {k: a(c) for k, a in ms.items()}
    marks["prior"] = marks["joint"][:, :1].expand(-1, 2)
    marks["simple"] = mechanical(c)
    marks["moment"] = centroid(c)
    z = encode(m, x)
    out = {}
    restored = None
    for key, v in marks.items():
        saved = store(z, w, v)
        read, base = observe(saved, w)
        assert torch.equal(v, read) and torch.isfinite(saved).all()
        out[key] = read
        if restored is not None:
            assert torch.equal(restored, base)
        restored = base
    y = decode(restored, w)
    out["direct"] = mechanical(views(y))
    out["moment_direct"] = centroid(views(y))
    drift = float(((quote(z, w) - quote(restored, w)).abs() * z[:, 2:3, None]).max())
    return out, y, drift, z, restored


def fit_reader(f, y):
    phi = torch.stack([torch.ones_like(f), f], -1).flatten(0, 1).double()
    return torch.linalg.lstsq(phi, y.flatten().double(), driver="gelsd").solution


def compare(x, y, pred, out, drift, coefs, shift):
    # y[:,0] and y[:,1] are actual orientation products, never used in optimization.
    expected = y[:, 0] == y[:, 1]
    result = {}
    summary = {}
    for key, f in out.items():
        # The first view is physically identical within each quartet.
        assert (f.view(-1, 4, 2)[:, :, 0].diff(dim=1) == 0).all() or key in (
            "direct",
            "moment_direct",
        )
        if key in ["direct", "simple", "moment", "moment_direct"]:
            hat = f
        else:
            a, b = coefs["joint" if key == "prior" else key]
            hat = f.double() * b + a
        hit = hat.sign() == y
        complete = hit[:, 1].reshape(-1, 4).all(1)
        result[key] = dict(
            first=avg(hit[:, 0]),
            actual=avg(hit[:, 1]),
            expected=avg(hit[expected, 1]),
            surprise=avg(hit[~expected, 1]),
            balanced_mse=avg((hat[:, 1] - y[:, 1]) ** 2),
            complete=int(complete.sum()),
            success=complete.int().tolist(),
            mark_first_range=float(f[:, 0].reshape(-1, 4).diff(dim=1).abs().max()),
        )
        summary[key] = complete
    for key in (
        "single",
        "initial",
        "prior",
        "simple",
        "direct",
        "moment",
        "moment_direct",
    ):
        delta = (summary["joint"].int() - summary[key].int()).float()
        ix = torch.randint(
            len(delta), (CFG["resamples"], len(delta)), generator=stream(951883)
        )
        ci = torch.quantile(delta[ix].mean(1), torch.tensor([0.025, 0.975]))
        result[key].update(joint_minus_method=avg(delta), interval=ci.tolist())
    # All checked prices use the unrounded learned affine decoder.
    extreme = x[:, :, 3].abs().amax(1)
    at = x[:, :, 3].abs() == extreme[:, None]
    moved = (pred[:, :, 3] - x[:, :, 3]).abs()
    return dict(
        shift=shift,
        methods=result,
        drift=drift,
        extreme_hit=avg(moved[at] < 0.5),
        all_four=avg((pred - x).abs().amax(2) < 0.5),
        surprise_four=avg((pred - x)[~expected].abs().amax(2) < 0.5),
        surprise_max=float(moved[~expected].max()),
    )


@torch.no_grad()
def jump(m, w, ms):
    # Matched surprise after 32 flat bars. Only the last quarter can change.
    g = stream(742044)
    n = 64
    base = torch.randint(-1, 2, (n, 512), generator=g).float()
    base[:, 352:] = 0
    t = torch.randint(384, 497, (n,), generator=g)
    jump = torch.tensor([0.0, -8.0, -1.0, 1.0, 8.0])
    c = (
        base[:, None, :]
        + (torch.arange(512)[None, None, :] >= t[:, None, None]) * jump[None, :, None]
    )
    c = c.reshape(-1, 512)
    op = torch.nn.functional.pad(c[:, :-1], (1, 0))
    x = torch.stack([op, torch.maximum(c, op), torch.minimum(c, op), c], 2)
    marks, decoded, drift, _, _ = write_check(m, w, ms, x)
    assert (marks["joint"].reshape(n, 5, 2)[:, :, 0].diff(dim=1) == 0).all()
    truth, read = x.reshape(n, 5, 512, 4), decoded.reshape(n, 5, 512, 4)
    residual = (read - read[:, :1]) - (truth - truth[:, :1])
    at = read[torch.arange(n), :, t, 3]
    delta = at - at[:, :1]
    return dict(
        drift=drift,
        max_change_error=float(residual.abs().max()),
        mean_delta=delta.mean(0).tolist(),
        four=avg((read - truth).abs().amax(-1) < 0.5),
        responded=avg(residual[:, 1:].abs().flatten(2).amax(-1) < 0.5),
        flat_false=avg(read[:, :1, 385:, 3].diff(dim=2).abs() >= 0.5),
        at_hit=avg((delta[:, 1:] - jump[1:]).abs() < 0.5),
    )


@torch.no_grad()
def measure(m, w, ms):
    g = stream(CFG["probe"])
    x, y = sample(g, CFG["calibration"], aligned=False)
    out, _, _, _, _ = write_check(m, w, ms, x)
    coefs = {k: fit_reader(out[k], y) for k in ms}
    results = {}
    for key in ("check", "shift"):
        shift = key == "shift"
        x, y = panel(stream(CFG[key]), CFG["examples"], shift)
        out, pred, drift, _, _ = write_check(m, w, ms, x)
        results[key] = compare(x, y, pred, out, drift, coefs, shift)
    x, tick = candles(stream(CFG["price"]), CFG["examples"], 512)
    _, pred, _, z, rz = write_check(m, w, ms, x)
    change = float(
        (
            (quote(z, w) - quote(rz, w)).abs() * (z[:, 2:3, None] / tick[:, :, None])
        ).max()
    )
    results["prices"] = dict(
        before=price(x, decode(z, w), tick), after=price(x, pred, tick), change=change
    )
    results["jump"] = jump(m, w, ms)
    return results, coefs


def judge(data):
    p = data["prices"]
    old, new = p["before"], p["after"]
    floors = dict(
        four=0.98, early=0.98, recent=0.98, first=0.90, one=0.98, turn_recall=0.90
    )
    safe = (
        p["change"] <= 0.002
        and all(new[k] >= max(v, old[k] - 0.02) for k, v in floors.items())
        and new["turn_false"] <= min(0.30, old["turn_false"] + 0.02)
    )
    jump_stats = data["jump"]
    safe = (
        safe
        and jump_stats["drift"] <= 0.002
        and min(jump_stats[k] for k in ["at_hit", "responded", "four"]) >= 0.98
        and jump_stats["flat_false"] <= 0.02
    )
    panels = {}
    for key in ("check", "shift"):
        q = data[key]
        safe = (
            safe
            and q["drift"] <= 0.002
            and min(q["surprise_four"], q["extreme_hit"], q["all_four"]) >= 0.98
        )
        r = q["methods"]
        joint = r["joint"]
        panels[key] = dict(
            recovered=min(joint["first"], joint["expected"], joint["surprise"]) >= 0.9
            and joint["complete"] >= 96,
            learned=all(
                joint["complete"] - r[t]["complete"] >= 16 and r[t]["interval"][0] > 0
                for t in ("initial", "single", "prior")
            ),
            above_simple=all(
                r[t]["interval"][0] > 0
                for t in ("simple", "direct", "moment", "moment_direct")
            ),
        )
    return dict(price_protected=safe, panels=panels)


def run(path, seed, replay):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.__version__ == "2.8.0"
    release = verify()
    start = time.monotonic()
    m = parent(path, "J", seed)
    parent_hash = digest(m)
    ms = models(seed)
    init = digest(ms["initial"])
    assert all(digest(mm) == init for mm in ms.values())
    opt = optimizer(ms)
    dest = ROOT / "runs" / f"pair-{seed}.pt"
    dest.parent.mkdir(exist_ok=True)
    if not replay:
        g = stream(CFG["fit"])
        n = CFG["calibration"] // 2
        x = torch.cat([walk(g, n, 512), loose(g, n, 512)])
        w = calibrate(encode(m, x), x)
        hist = train(ms, opt)
        stats, coefs = measure(m, w, ms)
        assert parent_hash == digest(m)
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
        result = dict(
            release=release,
            seed=seed,
            parent=parent_hash,
            init=init,
            sha=sha(dest),
            learned_parameters=sum(p.numel() for p in ms["joint"].parameters()),
            history=hist,
            stats=stats,
            checks=judge(stats),
            seconds=time.monotonic() - start,
        )
        emit(f"pair-{seed}.json", result)
        print(seed, result["checks"], round(result["seconds"], 1), flush=True)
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
        assert all(int(s["step"]) == CFG["steps"] for s in opt.state.values())
        stats, coefs = measure(m, state["w"], ms)
        assert all(torch.equal(v, state["coefs"][k]) for k, v in coefs.items())
        assert r["stats"] == stats and r["checks"] == judge(stats)
        emit(f"replay-{seed}.json", dict(sha=r["sha"], release=release, restored=True))
        print(seed, "replayed", flush=True)


if __name__ == "__main__":
    assert sys.argv[3] in ("run", "replay")
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "replay")
