import math, time, hashlib, sys, json, subprocess
from pathlib import Path
import torch
from .model import Model, D, ortho
from .observe import (
    normal,
    prices,
    retain,
    pair_questions,
    ordered_raw,
    assess_order,
    read,
    generator,
)
from .tape import direct_loss, walk, N, scale
from .seal import check, save

SEEDS = (1101, 1102)
STEPS = 2048
ARMS = ("random", "aligned")


def fingerprint(items):
    h = hashlib.sha256()
    for x in items:
        h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def start(net, cal, apply):
    # Fit to uncentered second moment. Orthogonal random rotation per stage.
    # Both arms calculate every direction, only one changes the initial fold matrices.
    gen = generator(3417)
    q = ortho(net.joint.time)
    v = torch.cat([q @ net.hidden(normal(x)) for x in cal.split(2 if N == 512 else 16)])
    out = []
    for b in net.joint.fold:
        t = v.reshape(-1, 2 * D).double()
        vals, directions = torch.linalg.eigh(t.T @ t)
        choose = directions[:, -D:]
        mix = ortho(torch.randn(D, D, dtype=torch.float64, generator=gen))
        proj = (choose @ mix).float()
        if apply:
            b.copy_(proj)
        out.append(float(vals[-D:].sum() / vals.sum()))
        v = v.reshape(len(v), -1, 2 * D) @ proj
    return out


def baseline(seed):
    torch.manual_seed(seed)
    net = Model()
    assert sum(len(p) for p in net.groups()) == len(list(net.parameters()))
    return net


def lr(k):
    a = max(0, k - 64) / (STEPS - 64)
    return min(1, k / 64) * (0.0001 + 0.0014 * (1 + math.cos(math.pi * a)) / 2)


def loss(net, x):
    m = net.joint.matrices()
    return direct_loss(net.decode(net.encode(x, m), m), x)


def common(net, cal, seed, arm):
    unchanged = [
        v for k, v in net.named_parameters() if not k.startswith("joint.fold.")
    ]
    rest = fingerprint(unchanged)
    init = fingerprint(net.parameters())
    diag = start(net, cal, arm == "aligned")
    assert rest == fingerprint(unchanged)
    return dict(
        seed=seed,
        arm=arm,
        dim=N,
        init=init,
        rest=rest,
        steps=0,
        fit=fingerprint((cal,)),
        top_energy=diag,
        start=fingerprint(net.parameters()),
        parameters=sum(v.numel() for v in net.parameters()),
    )


def checks():
    tr, te = pair_questions(512, 28941), pair_questions(384, 28942)
    assert not set(fingerprint([q]) for q in tr[0]) & set(
        fingerprint([q]) for q in te[0]
    )
    return (tr, te)


def end(net, bank):
    with torch.no_grad():
        x = walk(512, generator(358147))
        z, y = read(net, x)
        scores = prices(x, y)
        # Independent single edit and spillover on both sides of the window.
        w = []
        for i in (0, -1):
            for f, a in ((1, 1), (2, -1)):
                u = x.clone()
                u[:, i, f] += a
                _, v = read(net, u)
                err = ((v - y) - (u - x)).abs()
                w.append(float((err.amax((1, 2)) < 0.5).float().mean()))
        return dict(
            prices=scores,
            wick=w,
            retention=retain(net, x[:64]),
            order=assess_order(net, bank, True),
            bytes=fingerprint((z, y)),
        )


def train(seed, arm, out, commit):
    net = baseline(seed)
    tape = walk(STEPS * 8, generator(seed + 40500))
    info = common(net, tape[:96], seed, arm)
    data = normal(tape).view(STEPS, 8, N, 4)
    bank = checks()
    info.update(
        revision=commit,
        train=fingerprint([data]),
        raw=ordered_raw(bank),
        before_order=assess_order(net, bank, False),
        before_retention=retain(net, walk(64, generator(358147))),
    )
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr(1), weight_decay=0.01, foreach=False
    )
    logs = []
    clock = time.monotonic()
    for k, x in enumerate(data, 1):
        opt.param_groups[0]["lr"] = lr(k)
        opt.zero_grad(set_to_none=True)
        p = loss(net, x)
        p.backward()
        norms = [
            float(torch.nn.utils.clip_grad_norm_(g, 1, error_if_nonfinite=True))
            for g in net.groups()
        ]
        opt.step()
        if k in (1, 32, 128, 256, 512, 1024, 1536, 2048):
            with torch.no_grad():
                v = walk(64, generator(28810))
                _, pred = read(net, v)
                a = prices(v, pred)
                a.pop("per")
            logs.append(dict(step=k, loss=float(p.detach()), grad=norms, monitor=a))
            print(
                seed,
                arm,
                k,
                round(a["mae"], 5),
                round(a["quote"], 4),
                round(time.monotonic() - clock, 2),
                flush=True,
            )
    info.update(
        steps=k,
        time_s=time.monotonic() - clock,
        curve=logs,
        final=fingerprint(net.parameters()),
        result=end(net, bank),
    )
    save(out / "result.json", info)
    torch.save(
        dict(model=net.state_dict(), optimizer=opt.state_dict(), seed=seed, step=k),
        out / "last.pt",
    )
    subprocess.run(
        [sys.executable, "-m", "src.run", "replay", str(seed), arm, str(out)],
        check=True,
    )


def replay(seed, arm, out, commit):
    info = json.loads((out / "result.json").read_text())
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert (
        info["revision"] == commit
        and info["arm"] == arm
        and info["seed"] == ck["seed"] == seed
    )
    net = baseline(seed)
    net.load_state_dict(ck["model"], strict=True)
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr(1), weight_decay=0.01, foreach=False
    )
    opt.load_state_dict(ck["optimizer"])
    assert (
        all(v["step"] == STEPS for v in opt.state.values())
        and ck["step"] == info["steps"] == STEPS
    )
    assert (
        fingerprint(net.parameters()) == info["final"]
        and end(net, checks()) == info["result"]
    )
    print("Clean replay passed", seed, arm, flush=True)


def full(seed, arm, out, commit):
    net = baseline(seed)
    clock = time.monotonic()
    info = common(net, walk(96, generator(seed + 40500)), seed, arm)
    print("512 calibrated", seed, arm, round(time.monotonic() - clock, 1), flush=True)
    x = walk(16, generator(358148))
    r = retain(net, x)
    with torch.no_grad():
        # No calibration or test window is included in this independent gradient pass.
        z = net.record(normal(x[:1]), scale(x[:1]))
        a = net.restore(z)
        b = net.restore(
            torch.frombuffer(bytearray(z.numpy().tobytes()), dtype=torch.float32)
            .clone()
            .view_as(z)
        )
        assert torch.equal(a, b) and torch.isfinite(a).all()
    p = loss(net, normal(walk(1, generator(358160))))
    p.backward()
    norms = [
        math.sqrt(sum(float(v.grad.double().square().sum()) for v in g))
        for g in net.groups()
    ]
    assert all(0 < t < 1e9 for t in norms)
    info.update(
        revision=commit,
        retention=r,
        check=fingerprint([a, z]),
        loss=float(p.detach()),
        grad=norms,
        time_s=time.monotonic() - clock,
    )
    save(out / "result.json", info)
    print("Full", seed, arm, r["mean"], r["p10"], norms, info["time_s"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1 if N == 64 else 4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.__version__ == "2.8.0"
    mode, seed, arm, out = sys.argv[1:]
    seed = int(seed)
    out = Path(out)
    assert (
        seed in SEEDS
        and arm in ARMS
        and ((N == 64 and mode in ("train", "replay")) or (N == 512 and mode == "full"))
    )
    commit = check()
    if mode != "replay":
        out.mkdir(exist_ok=False)
    {"train": train, "replay": replay, "full": full}[mode](seed, arm, out, commit)
