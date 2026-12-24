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
from .path import Attention, addresses, chord, errors, render
from .price import avg, price
from .scenes import bend, candles, loose, stream, walk
from .slot import calibrate, decode, directional, quote, shortlist, store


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


@torch.no_grad()
def pack(m, x):
    z = torch.cat([m.encode(v) for v in x.split(CFG["eval_batch"])])
    assert torch.isfinite(z).all() and z.shape == (len(x), 4096)
    return z.clone()


def mix(g, b, n):
    return torch.cat([walk(g, b // 2, n), loose(g, b - b // 2, n)])


def models(seed):
    torch.manual_seed(seed)
    t = Attention(True)
    b = copy.deepcopy(t)
    b.ordered = False
    return {"T": t, "B": b, "I": copy.deepcopy(t).requires_grad_(False)}


def training(m, ms, w):
    opt = torch.optim.AdamW([ms["T"].w, ms["B"].w], lr=CFG["lr"], weight_decay=0.0)
    gen = stream(CFG["train_seed"])
    hh = hashlib.sha256()
    init = {k: digest(model) for k, model in ms.items()}
    assert len(set(init.values())) == 1
    log = []
    stats = torch.zeros(2, 3, dtype=torch.float64)
    grad_path = []
    for i in range(CFG["steps"]):
        x = walk(gen, CFG["batch"], CFG["lengths"][i % 3])
        hh.update(x.numpy().tobytes())
        z = m.encode(x)
        q = quote(z, w).detach()
        y = x / z[:, 2:3, None]
        err = errors(q, y)
        denom = (chord(q) - y).square().mean((1, 2)).clamp_min(1e-8)
        costs = err / denom[:, None]
        lr = CFG["end_lr"] + (CFG["lr"] - CFG["end_lr"]) * 0.5 * (
            1 + math.cos(math.pi * i / (CFG["steps"] - 1))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for j, k in enumerate(["T", "B"]):
            logits = ms[k](q)
            pi = logits.softmax(1)
            risk = (pi * costs).sum(1)
            if i in [0, CFG["steps"] - 1]:
                observed = torch.autograd.grad(risk.mean(), logits, retain_graph=True)[
                    0
                ]
                expected = pi * (costs - risk[:, None]) / len(q)
                torch.testing.assert_close(observed, expected, atol=2e-7, rtol=1e-5)
                if k == "T":
                    grad_path.append(
                        dict(
                            step=i + 1,
                            gradient_max_defect=float(
                                (observed - expected).abs().max().detach()
                            ),
                            path_weight=float(ms[k].w[2].norm().detach()),
                        )
                    )
            risk.mean().backward()
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    ms[k].parameters(), 1.0, error_if_nonfinite=True
                )
            )
            stats[j] += torch.tensor(
                [
                    risk.mean().item(),
                    costs.gather(1, pi.argmax(1)[:, None]).mean().item(),
                    norm,
                ]
            )
        opt.step()
        if (i + 1) % 256 == 0:
            log.append(dict(step=i + 1, T_B=(stats / 256).tolist()))
            stats.zero_()
    assert init["I"] == digest(ms["I"])
    return opt, dict(stream=hh.hexdigest(), history=log, init=init, gradient=grad_path)


def metric(x):
    return (x.square().mean((1, 2))).double()


@torch.no_grad()
def evaluate(m, ms, w, x, pivot=None, tick=None):
    keys = CFG["methods"]
    data = {k: [] for k in keys}
    base = []
    best = []
    trace = {k: [] for k in keys}
    move = {k: [] for k in keys}
    old = []
    match = []
    corr = []
    drift = 0.0
    weak = None
    if pivot is not None:
        seq = torch.arange(1, x.shape[1])[None, :]
        weak = ((pivot[:, None] - seq).sign() * (x[:, 1:, 3] - x[:, 1:, 0])).sum(1)
        # Generator amplitudes are quarter units. A sum of differences between
        # FP32 opens and closes need not hit a binary-exact quarter unit.
        # Check construction only. Do not round or modify the scoring target.
        grid = (4 * weak.abs().double()).round()
        assert ((grid >= 1) & (grid <= 3)).all()
        assert (weak.abs().double() - grid / 4).abs().max() <= 8 * 2.0**-20
        assert torch.equal(
            weak.sign().view(-1, 4),
            weak.new_tensor([[-1, 1, 1, -1]]).expand(len(x) // 4, -1),
        )
    for off in range(0, len(x), CFG["eval_batch"]):
        v = x[off : off + CFG["eval_batch"]]
        z = m.encode(v)
        q = quote(z, w)
        y = v / z[:, 2:3, None]
        base.append(metric(y - chord(q)))
        e = errors(q.double(), y.double())
        best.append(e.amin(1))
        if tick is not None:
            old.append(decode(z, w))
        for key, k in addresses(ms, q).items():
            written = store(z, w, k)
            # Simulated independent FP32 export; never reuse the selected address in the reader.
            saved = torch.frombuffer(
                bytearray(written.contiguous().numpy().tobytes()), dtype=torch.float32
            ).view(-1, 4096)
            pos, triple = shortlist(saved, w)
            assert torch.equal(k, pos)
            pred = render(pos, triple, y.size(1))
            err = metric(y - pred)
            data[key].append(err)
            assert torch.isfinite(saved).all()
            trace[key].append(pos)
            if pivot is not None:
                move[key].append(directional(saved, w) * saved[:, 2])
            if tick is not None:
                raw = quote(saved, w)
                diff = (raw - q).abs() * (
                    z[:, 2:3, None] / tick[off : off + len(v), :, None]
                )
                drift = max(drift, float(diff.amax()))
                if key == "T":
                    match.append(decode(saved, w))
            # Checks independently computed gain against actual stored, hard, three-row read.
            if key == "G":
                corr.append((err - e.gather(1, pos[:, None] - 1)[:, 0]).abs())
    base, best = torch.cat(base), torch.cat(best)
    assert base.min() > 0
    rows = {}
    for key in keys:
        cost = torch.cat(data[key])
        pos = torch.cat(trace[key])
        row = dict(
            mean_risk=avg(cost / base),
            relative_to_line=float(cost.sum() / base.sum()),
            risk=(cost / base).tolist(),
            addresses=pos.tolist(),
        )
        if pivot is not None:
            success = (pos - pivot).abs() <= x.size(1) // 32
            mark = torch.cat(move[key])
            price_pass = (mark - weak).abs() < 0.25
            row.update(
                four=int(success.view(-1, 4).all(1).sum()),
                marker=int(price_pass.view(-1, 4).all(1).sum()),
                both=int((price_pass & success).view(-1, 4).all(1).sum()),
            )
        rows[key] = row
    out = dict(
        n=len(x),
        results=rows,
        best_mean_risk=avg(best / base),
        gain_defect=float(torch.cat(corr).max()),
    )
    if tick is not None:
        out.update(
            price_before=price(x, torch.cat(old), tick),
            price_after=price(x, torch.cat(match), tick),
            drift=drift,
        )
    return out


@torch.no_grad()
def spike(m, ms, w):
    # Exactly one tick of wick. Scale is recomputed normally for both windows.
    events = [(i, j, s) for i in (1, 94, 255, 510) for j, s in ((1, 1.0), (2, -1.0))]
    x = torch.zeros(len(events), 512, 4)
    for row, (i, j, s) in enumerate(events):
        x[row, i, j] = s

    def scan(u):
        z = pack(m, u)
        k = addresses(ms, quote(z, w))["T"]
        saved = store(z, w, k).clone()
        pos, triple = shortlist(saved, w)
        assert torch.equal(k, pos)
        return decode(saved, w), render(pos, triple, 512) * saved[:, 2:3, None], pos

    y0, c0, _ = scan(torch.zeros_like(x))
    y, c, k = scan(x)
    return [
        dict(
            index=i + 1,
            field=j,
            pivot=int(k[r]) + 1,
            full_response=float((y - y0)[r, i, j] * s),
            rough_response=float((c - c0)[r, i, j] * s),
            full_max_error=float((y[r] - x[r]).abs().amax()),
            full_change_defect=float((y[r] - y0[r] - x[r]).abs().amax()),
        )
        for r, (i, j, s) in enumerate(events)
    ]


def audits(m, ms, w):
    n = CFG["examples"]
    x, h = bend(stream(CFG["bend_seed"]), CFG["controls"])
    assert (
        hashlib.sha256(x.numpy().tobytes()).hexdigest()
        == "bb1ecf10ea45817fbc48bd87ec6d684f1ca55f2b7e460aeca73773fdb622cb03"
    )
    y, t = candles(stream(CFG["grid_seed"]), n, 512)
    return dict(
        spike=spike(m, ms, w),
        walk=evaluate(m, ms, w, walk(stream(CFG["walk_seed"]), n, 512)),
        shake=evaluate(m, ms, w, loose(stream(CFG["noise_seed"]), n, 512)),
        turns=evaluate(m, ms, w, x, pivot=h),
        grid=evaluate(m, ms, w, y, tick=t),
    )


def run(path, arm, seed, mode):
    rev = verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert mode in ("screen", "replay") and torch.__version__ == "2.8.0"
    start = time.monotonic()
    m = parent(path, arm, seed)
    name = f"{arm}-{seed}"
    parent_id = digest(m)
    ms = models(seed)
    dest = ROOT / "runs" / (name + ".pt")
    dest.parent.mkdir(exist_ok=True)
    if mode == "screen":
        x = mix(stream(CFG["fit_seed"]), CFG["calibration"], 512)
        w = calibrate(pack(m, x), x)
        opt, train = training(m, ms, w)
        results = audits(m, ms, w)
        assert parent_id == digest(m)
        with dest.open("xb") as out:
            torch.save(
                dict(
                    rev=rev,
                    arm=arm,
                    seed=seed,
                    w=w,
                    ms={k: model.state_dict() for k, model in ms.items()},
                    opt=opt.state_dict(),
                    parent=parent_id,
                    steps=CFG["steps"],
                ),
                out,
            )
        emit(
            name + ".json",
            dict(
                release=rev,
                parent=parent_id,
                sha=sha(dest),
                train=train,
                seconds=time.monotonic() - start,
                **results,
            ),
        )
        print(name, "completed", round(time.monotonic() - start, 1), flush=True)
    else:
        expected = read(ROOT / "reports" / "20261224_cpu" / (name + ".json"))
        assert expected["sha"] == sha(dest)
        state = torch.load(dest, map_location="cpu", weights_only=True)
        assert (rev, arm, seed, parent_id) == (
            state["rev"],
            state["arm"],
            state["seed"],
            state["parent"],
        )
        for k, model in ms.items():
            model.load_state_dict(state["ms"][k])
        opt = torch.optim.AdamW([ms["T"].w, ms["B"].w])
        opt.load_state_dict(state["opt"])
        assert len(opt.state) == 2 and all(
            int(s["step"]) == CFG["steps"] for s in opt.state.values()
        )
        results = audits(m, ms, state["w"])
        assert all(results[k] == expected[k] for k in results)
        emit(
            name + "-recheck.json",
            dict(sha=expected["sha"], replayed=True, release=rev),
        )
        print(name, "restored", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
