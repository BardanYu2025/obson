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
from .scenes import candles, loose, quartet, stream, walk
from .write import (
    Choice,
    affine,
    answers,
    binary,
    calibrate,
    decode,
    gates,
    indices,
    quote,
    rows,
    summarize,
    write,
)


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
    joint = Choice(True)
    separate = copy.deepcopy(joint)
    separate.joint = False
    return dict(R=joint, A=separate, I=copy.deepcopy(joint).requires_grad_(False))


def fit(m, ms, w):
    g = stream(CFG["train_seed"])
    opt = torch.optim.AdamW(
        [p for key in ["R", "A"] for p in ms[key].parameters()],
        lr=CFG["lr"],
        weight_decay=0.0,
    )
    history = []
    hh = hashlib.sha256()
    for step in range(CFG["steps"]):
        n = CFG["lengths"][step % 3]
        x = mix(g, CFG["batch"], n)
        hh.update(x.numpy().tobytes())
        z = m.encode(x)
        r = rows(z)
        q = quote(z, w)[:, 1:]
        truth = x[:, 1:] / z[:, 2:3, None]
        target = torch.stack([truth[:, :, 1].amax(1), truth[:, :, 2].amin(1)], 1)
        lr = CFG["end_lr"] + (CFG["lr"] - CFG["end_lr"]) * 0.5 * (
            1 + math.cos(math.pi * step / (CFG["steps"] - 1))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        losses = []
        for key in ("R", "A"):
            pi = ms[key](r, q[:, :, 3])
            pred = torch.stack(
                [(pi.sum(2) * q[:, :, 1]).sum(1), (pi.sum(1) * q[:, :, 2]).sum(1)], 1
            )
            loss = (pred - target).abs().mean()
            losses.append(float(loss.detach()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                ms[key].parameters(), 1.0, error_if_nonfinite=True
            )
        opt.step()
        if step == 0 or (step + 1) % 256 == 0:
            history.append([step + 1, *losses])
    return opt, dict(log=history, stream=hh.hexdigest())


def make(z, w, ms):
    if rows(z).size(1) < 3:
        for key in CFG["methods"]:
            yield key, z.clone()
        return
    y = quote(z, w)[:, 1:]
    p = {k: m(rows(z), y[:, :, 3]) for k, m in ms.items()}
    for key in CFG["methods"]:
        if key == "L":
            yield key, z
        else:
            g = binary(y) if key == "H" else gates(p.get(key, p["R"]), key)
            yield key, write(z, w, g)


def observe(m, w, ms, x):
    features = {k: [] for k in CFG["methods"]}
    direct = []
    yy = []
    paired = []
    for v in x.split(CFG["eval_batch"]):
        z = m.encode(v)
        direct.append(answers(quote(z, w)[:, 1:]))
        yy.append(answers(v[:, 1:] / z[:, 2:3, None]))
        u = quote(z, w)[:, 1:]
        a, b = indices(v[:, 1:])
        joint = []
        for method in ["R", "A", "I"]:
            p = ms[method](rows(z), u[:, :, 3])
            hit = p.flatten(1).argmax(1) == a * u.size(1) + b
            mass = p[torch.arange(len(a)), a, b]
            joint.extend([hit.float(), mass])
        paired.append(torch.stack(joint, 1))
        for key, out in make(z, w, ms):
            assert out.data_ptr() != z.data_ptr() or key == "L"
            features[key].append(summarize(out.clone()))
    return (
        {k: torch.cat(v) for k, v in features.items()},
        torch.cat(yy).double(),
        torch.cat(direct).double(),
        torch.cat(paired).mean(0).tolist(),
    )


def probes(features, y):
    ans = {}
    for key, a in features.items():
        mid = a.mean(0, keepdim=True)
        b = a - mid
        # Isotropic ridge in all eight coordinates. Identical observation opportunities.
        gram = b.T @ b
        beta = torch.linalg.solve(
            gram + 1e-7 * torch.trace(gram) / 8 * torch.eye(8, dtype=b.dtype),
            b.T @ (y - y.mean(0)),
        )
        ans[key] = torch.cat([beta, y.mean(0, keepdim=True) - mid @ beta])
    return ans


def testset(m, w, ms, x, pr, challenge=False):
    f, y, ref, location = observe(m, w, ms, x)
    if challenge:
        assert torch.equal(
            y[:, 1].sign().reshape(-1, 4),
            torch.tensor([[1.0, -1.0, -1.0, 1.0]]).expand(len(y) // 4, -1),
        )
    values = {}
    guesses = {k: affine(v, pr[k]) for k, v in f.items()}
    guesses["arithmetic"] = ref
    for key, hat in guesses.items():
        assert hat.isfinite().all()
        good = hat * y > 0
        ok = y[:, 0] != 0
        row = dict(
            order=avg(good[ok, 0]),
            body_rel=float((hat[:, 1] - y[:, 1]).abs().sum() / y[:, 1].abs().sum()),
            abs_err=(hat[:, 1] - y[:, 1]).abs().tolist(),
        )
        if challenge:
            sign = good[:, 1].view(-1, 4).all(1)
            precise = (
                ((hat[:, 1] - y[:, 1]).abs() < y[:, 1].abs() * 0.5).view(-1, 4).all(1)
            )
            row.update(
                sign=int(sign.sum()),
                precise=int(precise.sum()),
                by_group=precise.int().tolist(),
            )
        values[key] = row
    return dict(
        methods=values,
        n=len(x),
        ordered=int(ok.sum()),
        absolute_target=y[:, 1].abs().tolist(),
        location=location,
    )


def price_check(m, w, ms, x, tick):
    out = {k: [] for k in [*CFG["methods"], "old", "old_after"]}
    drift = []
    for v, t in zip(x.split(4), tick.split(4)):
        z = m.encode(v)
        raw = quote(z, w)
        out["old"].append(m.decode(z)[0])
        for k, a in make(z, w, ms):
            assert a.shape == (len(v), 4096) and torch.equal(z[:, :8], a[:, :8])
            out[k].append(decode(a.clone(), w))
            drift.append(
                float(
                    (
                        (quote(a, w) - raw).abs() * (z[:, 2:3, None] / t[:, :, None])
                    ).max()
                )
            )
            if k == "R":
                out["old_after"].append(m.decode(a.clone())[0])
    vals = {k: price(x, torch.cat(y), tick) for k, y in out.items()}
    return dict(drift=max(drift), metrics=vals)


@torch.no_grad()
def check(m, w, ms):
    x = mix(stream(CFG["probe_seed"]), CFG["probe"], 512)
    f, y, _, _ = observe(m, w, ms, x)
    pr = probes(f, y)
    cases = quartet(stream(CFG["cross_seed"]), CFG["controls"])
    result = dict(
        walk=testset(
            m, w, ms, walk(stream(CFG["walk_seed"]), CFG["examples"], 512), pr
        ),
        crossed=testset(m, w, ms, cases, pr, True),
        price=price_check(
            m, w, ms, *candles(stream(CFG["price_seed"]), CFG["examples"], 512)
        ),
    )
    return result, pr


def run(path, arm, seed, replay):
    rev = verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.__version__ == "2.8.0"
    start = time.monotonic()
    m = parent(path, arm, seed)
    name = f"{arm}-{seed}"
    parent_id = digest(m)
    ms = models(seed)
    init = digest(ms["R"])
    assert all(digest(mm) == init for mm in ms.values())
    dest = ROOT / "runs" / (name + ".pt")
    dest.parent.mkdir(exist_ok=True)
    if not replay:
        x = mix(stream(CFG["fit_seed"]), CFG["calibration"], 512)
        w = calibrate(pack(m, x), x)
        opt, train = fit(m, ms, w)
        results, pr = check(m, w, ms)
        assert parent_id == digest(m)
        with dest.open("xb") as out:
            torch.save(
                dict(
                    rev=rev,
                    arm=arm,
                    seed=seed,
                    w=w,
                    pr=pr,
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
                init=init,
                parent=parent_id,
                params=sum(a.numel() for a in ms["R"].parameters()),
                null_defect=float((w["null"].T @ w["d"][:8]).abs().max()),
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
        opt = torch.optim.AdamW([p for k in ("R", "A") for p in ms[k].parameters()])
        opt.load_state_dict(state["opt"])
        assert all(int(s["step"]) == CFG["steps"] for s in opt.state.values())
        results, pr = check(m, state["w"], ms)
        assert all(torch.equal(pr[k], state["pr"][k]) for k in pr)
        assert all(results[k] == expected[k] for k in results)
        emit(
            name + "-recheck.json",
            dict(sha=expected["sha"], replayed=True, release=rev),
        )
        print(name, "restored all measurements", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4] == "replay")
