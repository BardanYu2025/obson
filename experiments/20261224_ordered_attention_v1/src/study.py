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
from .scenes import candles, loose, stream, walk, paired, panel
from .write import calibrate, decode, quote, store, observe
from .order import Writer, paired_loss, scan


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


def models(seed):
    torch.manual_seed(seed)
    base = Writer(True)
    ms = {k: copy.deepcopy(base) for k in CFG["methods"]}
    for k, m in ms.items():
        m.ordered = not k.endswith("clock")
        if k.startswith("initial"):
            m.requires_grad_(False)
    return ms


def optimizer(ms):
    return torch.optim.AdamW(
        [p for m in ms.values() for p in m.parameters() if p.requires_grad],
        lr=CFG["lr"],
        weight_decay=0.0,
    )


def train(ms, opt):
    g = stream(CFG["train"])
    exposure = hashlib.sha256()
    history = {}
    for i in range(CFG["steps"]):
        x, y, other = paired(g, CFG["batch"])
        for v in (x, y, other):
            exposure.update(v.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (
            CFG["end"]
            + (CFG["lr"] - CFG["end"])
            * (1 + math.cos(math.pi * i / (CFG["steps"] - 1)))
            / 2
        )
        trace = {}
        for k, m in ms.items():
            if k.startswith("initial"):
                continue
            pair = torch.cat([x, other if k.startswith("shared") else y])
            loss = paired_loss(m(pair)[:, -1])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                m.parameters(), 1.0, error_if_nonfinite=True
            )
            trace[k] = [float(loss.detach()), float(norm)]
        opt.step()
        if i == 0 or (i + 1) % 64 == 0:
            history[str(i + 1)] = trace
    return dict(exposure=exposure.hexdigest(), trace=history)


@torch.no_grad()
def encode(m, x):
    return torch.cat([m.encode(q) for q in x.split(CFG["evaluation_batch"])])


@torch.no_grad()
def write_check(m, w, ms, x):
    z = encode(m, x)
    prices = decode(z, w)
    restored = None
    out = {}
    for k, q in ms.items():
        # Writer sees only a calibrated projection from the old state.
        v = q(prices[:, :, 3])
        saved = store(z, w, v)
        read, base = observe(saved, w)
        assert torch.equal(v, read) and torch.isfinite(saved).all()
        out[k] = read
        if restored is not None:
            assert torch.equal(restored, base)
        restored = base
    pred = decode(restored, w)
    drift = float(((quote(z, w) - quote(restored, w)).abs() * z[:, 2:3, None]).max())
    return out, pred, drift, z, restored


def design(f):
    return torch.nn.functional.pad(f.double(), (1, 0), value=1.0)


def fit(f, signs):
    def ls(a, b):
        return torch.linalg.lstsq(design(a), b.double(), driver="gelsd").solution

    return dict(direction=ls(f[:, :8], signs), relation=ls(f[:, 8:], signs.prod(1)))


def predict(f, coef):
    return design(f[:, :8]) @ coef["direction"], design(f[:, 8:]) @ coef["relation"]


def compare(x, signs, out, y, drift, coefs):
    truth = signs.prod(1)
    scores = {k: predict(f, coefs[k]) for k, f in out.items()}
    scores.update(
        raw_scan=(None, scan(x[:, :, 3])), decoded_scan=(None, scan(y[:, :, 3]))
    )
    stats = {}
    success = {}
    for key, (d, r) in scores.items():
        correct = (r.sign() == truth).view(-1, 4)
        all_four = correct.all(1)
        success[key] = all_four
        row = dict(
            complete=int(all_four.sum()),
            by_cell=correct.sum(0).tolist(),
            hit=avg(correct),
            success=all_four.int().tolist(),
            same=avg(correct[:, [0, 3]]),
            opposite=avg(correct[:, [1, 2]]),
        )
        if d is not None:
            row.update(
                first=avg(d[:, 0].sign() == signs[:, 0]),
                second=avg(d[:, 1].sign() == signs[:, 1]),
                mse=avg((truth - r) ** 2),
            )
        stats[key] = row
    ix = torch.randint(
        len(all_four),
        (CFG["resamples"], len(all_four)),
        generator=stream(CFG["resample_seed"]),
    )
    for a, b in [("order", k) for k in scores if k != "order"] + [
        ("shared_order", "shared_clock")
    ]:
        diff = (success[a].int() - success[b].int()).double()
        interval = torch.quantile(
            diff[ix].mean(1), torch.tensor([0.025, 0.975], dtype=torch.float64)
        )
        stats[b][a + "_minus"] = dict(delta=int(diff.sum()), interval=interval.tolist())
    at = x[:, :, 3].abs() == x[:, :, 3].abs().amax(1, keepdim=True)
    return dict(
        methods=stats,
        all_four=avg((y - x).abs().amax(2) < 0.5),
        extreme_hit=avg((y[:, :, 3] - x[:, :, 3])[at].abs() < 0.5),
        drift=drift,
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
    x, y, _, _ = panel(stream(CFG["probe"]), CFG["calibration"] // 4, "check")
    out, *_ = write_check(m, w, ms, x)
    coefs = {k: fit(f, y) for k, f in out.items()}
    results = {}
    for key in CFG["panels"]:
        x, y, _, _ = panel(stream(CFG[key]), CFG["examples"], key)
        out, pred, drift, _, _ = write_check(m, w, ms, x)
        results[key] = compare(x, y, out, pred, drift, coefs)
        mirror = -x[:, :, [0, 2, 1, 3]]
        flip, _, mirror_drift, _, _ = write_check(m, w, ms, mirror)
        q = results[key]
        q["mirror_drift"] = mirror_drift
        for name in out:
            d, h = predict(out[name], coefs[name])
            md, mh = predict(flip[name], coefs[name])
            q["methods"][name].update(
                mirror_relation_flip=avg(h.sign() != mh.sign()),
                mirror_direction_unchanged=avg(d.sign() == md.sign()),
                mirror_hit=avg(mh.sign() == y.prod(1)),
                mirror_direction_hit=avg(md.sign() == -y),
            )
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
    for key in CFG["panels"]:
        p = data[key]
        safe = (
            safe
            and max(p["drift"], p["mirror_drift"]) <= 0.002
            and min(p["extreme_hit"], p["all_four"]) >= 0.98
        )
        r = p["methods"]
        a = r["order"]

        def benefit(k):
            d = r[k]["order_minus"]
            return d["delta"] >= 16 and d["interval"][0] > 0

        panels[key] = dict(
            readable=a["complete"] >= 96
            and min(a[x] for x in ("first", "second", "same", "opposite")) >= 0.9,
            mirror=a["mirror_relation_flip"] <= 0.02
            and a["mirror_direction_unchanged"] <= 0.02
            and min(a["mirror_hit"], a["mirror_direction_hit"]) >= 0.9,
            learned=benefit("initial"),
            clock_gain=benefit("clock"),
            confound_cost=benefit("shared_order"),
            above_scan=all(
                r[k]["order_minus"]["interval"][0] > 0
                for k in ["raw_scan", "decoded_scan"]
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
            learned_parameters=sum(p.numel() for p in ms["order"].parameters()),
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
        assert all(
            torch.equal(u, state["coefs"][k][j])
            for k, v in coefs.items()
            for j, u in v.items()
        )
        assert r["stats"] == stats and r["checks"] == judge(stats)
        emit(f"replay-{seed}.json", dict(sha=r["sha"], release=release, restored=True))
        print(seed, "replayed", flush=True)


if __name__ == "__main__":
    assert sys.argv[3] in ("run", "replay")
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "replay")
