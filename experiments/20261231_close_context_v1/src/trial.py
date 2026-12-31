"""One price warm start, three joint-training conditions, CPU and synthetic only."""

import sys, math, hashlib, time
from pathlib import Path
from statistics import median
import torch
from torch import nn
from base import ROOT, sha, read, ensure, save
from network import Screen, D
from objective import price
from paths import raw, tape
from measure import distances, price_stats, evaluate


def verify():
    for name, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / name) == h, name)
    return sha(ROOT / "release.json")


def restore(folder, seed):
    meta = read(ROOT / "configs/parents.json")[str(seed)]
    path = folder / f"{seed}-warm.pt"
    ensure(sha(path) == meta["checkpoint"], "synthetic parent")
    weights, _ = torch.load(path, weights_only=True, map_location="cpu")
    for name in ("beta", "adjust"):
        ensure(torch.count_nonzero(weights.pop(name)) == 0, "unused control")
    net = Screen()
    net.load_state_dict(weights, strict=True)
    for layer in net.encoder:
        layer.router.requires_grad_(False)
    return net


def fingerprint(net, head):
    return hashlib.sha256(
        b"".join(
            t.detach().numpy().tobytes() for m in (net, head) for t in m.parameters()
        )
    ).hexdigest()


def forward(net, head, x, arm):
    mats = net.joint.matrices()
    z = net.write(x, mats)[0]
    y = net.readback(z, mats)
    mem = net.joint.unpack(z, mats)
    if arm == "P":
        mem = mem.detach()
    u = head(mem[:, :-1] - mem[:, -1:]).squeeze(-1)
    distance = distances(x)
    inside = (u - distance).abs().mean()
    outside = (u.abs() - distance).abs().mean()
    return price(y, x), inside, outside, y


def stats(net, head, x):
    p, i, o, _ = forward(net, head, x, "I")
    params = [t for t in net.groups()[0] if t.requires_grad]

    def grad(v):
        g = torch.cat(
            [t.flatten() for t in torch.autograd.grad(v, params, retain_graph=True)]
        )
        ensure(torch.isfinite(g).all() and g.norm() > 0, "gradient")
        return g

    a, b, c = map(grad, (p, i, o))
    return dict(
        norm=[v.norm().item() for v in (a, b, c)],
        cos=[float(torch.nn.functional.cosine_similarity(a, v, dim=0)) for v in (b, c)],
    )


def weight(net, head):
    info = [stats(net, head, raw(tape(32, 914000 + i))) for i in range(8)]
    w = median(a / max(b, c) for a, b, c in [v["norm"] for v in info]) * 0.25
    return w, info


def run(path, seed, arm, dest):
    ensure(
        arm in ("P", "O", "I") and seed in (873, 874) and not dest.exists(), "identity"
    )
    release = verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    net = restore(path, seed)
    head = nn.Linear(D, 1, bias=False)
    rate, calibration = weight(net, head)
    groups = [[p for p in g if p.requires_grad] for g in net.groups()] + [
        list(head.parameters())
    ]
    opt = torch.optim.AdamW(
        [dict(params=g) for g in groups], weight_decay=0.01, foreach=False
    )
    row = dict(
        seed=seed,
        arm=arm,
        release=release,
        init=fingerprint(net, head),
        parent=sha(path / f"{seed}-warm.pt"),
        parameters=[sum(p.numel() for p in g) for g in groups],
        calibration=calibration,
        weight=rate,
        curve={},
    )
    data = hashlib.sha256()
    t0 = time.perf_counter()
    mon = raw(tape(256, 915000))
    for i in range(2049):
        if i:
            x = raw(tape(32, 916000 + i))
            data.update(x.numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            p, a, b, _ = forward(net, head, x, arm)
            loss = p + rate * (b if arm == "O" else a)
            ensure(torch.isfinite(loss), "finite loss")
            loss.backward()
            for j, (params, g) in enumerate(zip(groups, opt.param_groups, strict=True)):
                g["lr"] = (0.002 if j == 2 else 0.00015) * (
                    0.55 + 0.45 * math.cos(i * math.pi / 2048)
                )
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
        if i in (0, 128, 512, 1024, 1536, 2048):
            metrics = stats(net, head, mon[:32])
            with torch.no_grad():
                value, a, b, y = forward(net, head, mon, arm)
                trial = price_stats(mon, y)
                row["curve"][i] = dict(
                    price=trial,
                    objective=float(value),
                    direct=float(a),
                    after_abs=float(b),
                    diagnostic=metrics,
                )
                print(seed, arm, i, trial["mae"], float(a), float(b), flush=True)
    row.update(
        seconds=time.perf_counter() - t0,
        data=data.hexdigest(),
        end=fingerprint(net, head),
        scores=evaluate(net, head, arm, seed == 873 and arm == "P"),
    )
    save(dest, row)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
