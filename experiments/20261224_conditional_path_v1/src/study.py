import hashlib
import math
import sys
import time
import tarfile
import io
from pathlib import Path
import torch
from .identity import CFG, ROOT, read, sha, verify, emit
from .net import State
from .path import Reader, rows, quote, questions, payload, loss, fit_quotes
from .scenes import stream, mirror, walk, cases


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


def schedule(m):
    g = stream(CFG["train_seed"])
    data = []
    a, b = hashlib.sha256(), hashlib.sha256()
    for i in range(CFG["steps"]):
        n = CFG["lengths"][i % len(CFG["lengths"])]
        x = walk(g, CFG["batch"], n)
        with torch.no_grad():
            z = m.encode(x)
        a.update(x.numpy().tobytes())
        b.update(z.numpy().tobytes())
        data.append((z, x))
    return data, a.hexdigest(), b.hexdigest()


def fit(models, w, data):
    optim = torch.optim.AdamW(
        [p for m in models.values() for p in m.parameters()],
        lr=CFG["lr"],
        weight_decay=0.0,
    )
    initial = {k: digest(m) for k, m in models.items()}
    assert len(set(initial.values())) == 1
    log = []
    sums = {k: 0.0 for k in models}
    for step, (z, x) in enumerate(data):
        lr = CFG["end_lr"] + (CFG["lr"] - CFG["end_lr"]) * 0.5 * (
            1 + math.cos(math.pi * step / (len(data) - 1))
        )
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        for name, m in models.items():
            err = loss(m(z, w), x, z, name)
            assert torch.isfinite(err)
            sums[name] += float(err.detach())
            err.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        if (step + 1) % 384 == 0:
            log.append({k: v / 384 for k, v in sums.items()})
            sums = {k: 0.0 for k in models}
            print(step + 1, log[-1], flush=True)
    return initial, log, optim


def avg(v):
    return v.double().mean().item()


def predict(m, z, w):
    out = []
    marginals = []
    for p in z.split(CFG["eval_batch"]):
        f = m(p, w)
        marginals.append(f["marginal"])
        out.append(
            torch.stack(
                [
                    f["i"].float(),
                    f["k"].float(),
                    *[a * p[:, 2:3] for a in f["hard"] + f["soft"]],
                    f["marginal"].amax(2),
                ],
                2,
            )
        )
    return torch.cat(out), torch.cat(marginals)


def score(y, x):
    mass = None
    if isinstance(y, tuple):
        y, mass = y
    i, k = questions(x)
    a, b = payload(x[:, 1:], i, k)
    correct = (i == y[:, :, 0]) & (k == y[:, :, 1])

    def ratio(actual, target):
        return avg((actual - target).abs()) / avg(target.abs())

    return dict(
        anchor=avg(i == y[:, :, 0]),
        middle=avg(k == y[:, :, 1]),
        both=avg(correct),
        per_window=correct.int().tolist(),
        winner_weight=avg(y[:, :, 6]),
        target_weight=None
        if mass is None
        else avg(mass.gather(2, (k - 1)[:, :, None])),
        conditional_hard_body=avg((y[:, :, 3][correct] - b[correct]).abs())
        if correct.any()
        else None,
        next_close_hard=ratio(y[:, :, 2], a),
        next_close_soft=ratio(y[:, :, 4], a),
        body_hard=ratio(y[:, :, 3], b),
        body_soft=ratio(y[:, :, 5], b),
    )


def rule(r):
    i, k = questions(r)
    a, b = payload(r[:, 1:], i, k)
    return torch.stack([i.float(), k.float(), a, b, a, b, torch.ones_like(b)], 2)


def arithmetic(z, w):
    v = quote(rows(z), w) * z[:, 2:3, None]
    return rule(torch.nn.functional.pad(v, (0, 0, 1, 0)))


def cross_scores(y, x, side):
    i, k = questions(x)
    _, ans = payload(x[:, 1:], i, k)
    q = ans[:, side]
    assert torch.equal(
        q.reshape(-1, 4),
        q.new_tensor([2.0, -2.0, -2.0, 2.0])[None].expand(len(y) // 4, 4)
        * (1 - 2 * side),
    )
    address = (y[:, side, 0] == i[:, side]) & (y[:, side, 1] == k[:, side])

    def amount(f):
        return int(f.reshape(-1, 4).all(1).sum())

    def quality(col):
        r = y[:, side, col] / q
        return dict(
            sign=amount(r > 0),
            precise=amount((r - 1).abs() < 0.5),
            error=avg((r - 1).abs()),
            gain=avg(r),
        )

    return dict(
        position=amount(address),
        hard=quality(3),
        soft=quality(5),
        group=address.reshape(-1, 4).all(1).int().tolist(),
    )


@torch.no_grad()
def evaluate(m, models, w):
    out = {}
    for n in (32, 512):
        x = walk(stream(CFG["test_seed"] + n), CFG["test_count"], n)
        z = pack(m, x)
        y = torch.cat([m.decode(v)[0] for v in z.split(CFG["eval_batch"])])
        rows_by_method = {
            a: score(predict(reader, z, w), x) for a, reader in models.items()
        }
        rows_by_method["computed"] = score(arithmetic(z, w), x)
        rows_by_method["decoded"] = score(rule(y), x)
        assert score(rule(x), x)["both"] == 1
        out[str(n)] = rows_by_method
    variants = {k: [] for k in [*models, "computed", "decoded"]}
    for bg in (-4, 0, 4):
        base = cases(512, bg)
        for side, x in enumerate((base, mirror(base))):
            z = pack(m, x)
            assert (z[:, 2].reshape(-1, 4) == z[::4, 2:3]).all()
            y = torch.cat([m.decode(v)[0] for v in z.split(CFG["eval_batch"])])
            assert cross_scores(rule(x), x, side)["position"] == CFG["controls"]

            def add(name, v):
                variants[name].append(
                    dict(bg=bg, side=side, **cross_scores(v, x, side))
                )

            for name, reader in models.items():
                add(name, predict(reader, z, w)[0])
            add("computed", arithmetic(z, w))
            add("decoded", rule(y))
    out["challenge"] = variants
    return out


def run(source, arm, seed):
    rev = verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    stamp = time.monotonic()
    m = parent(source, arm, seed)
    md = digest(m)
    cal = walk(stream(CFG["fit_seed"]), 256, 64)
    w = fit_quotes(pack(m, cal), cal)
    data, xsha, zsha = schedule(m)
    models = {}
    for name in CFG["variants"]:
        torch.manual_seed(seed + 401)
        models[name] = Reader(name)
    init, log, opt = fit(models, w, data)
    dest = ROOT / "runs" / f"{arm}-{seed}.pt"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("xb") as f:
        torch.save(
            dict(
                states={k: v.state_dict() for k, v in models.items()},
                w=w,
                optimizer=opt.state_dict(),
                release=rev,
                parent=md,
            ),
            f,
        )
    restored = torch.load(dest, weights_only=True, map_location="cpu")
    end = {a: digest(o) for a, o in models.items()}
    fresh = {a: Reader(a).eval() for a in models}
    for a, o in fresh.items():
        o.load_state_dict(restored["states"][a])
        assert digest(o) == end[a]
    assert torch.equal(restored["w"], w)
    results = evaluate(m, fresh, restored["w"])
    assert digest(m) == md
    emit(
        f"{arm}-{seed}.json",
        dict(
            release=rev,
            seed=seed,
            arm=arm,
            init=init,
            parent=md,
            torch=torch.__version__,
            steps=len(data),
            weights=sha(dest),
            last=end,
            stream=xsha,
            z=zsha,
            training=log,
            angles={a: [o.time.tolist(), o.price.tolist()] for a, o in models.items()},
            evaluation=results,
            seconds=time.monotonic() - stamp,
        ),
    )
    print("completed", arm, seed, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
