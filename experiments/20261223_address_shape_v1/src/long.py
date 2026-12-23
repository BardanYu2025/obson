"""A sampled-prefix scale stress. Artificial prices only, hidden width 32."""

import sys
import math
import hashlib
import torch
from .identity import verify, emit
from .screen import SEEDS, BETA, make, scale, probe_prefix, assess
from .net import factors, components, mass
from .frame import Frame


def digest(*vals):
    return hashlib.sha256(
        b"".join(t.detach().numpy().tobytes() for t in vals)
    ).hexdigest()


def run(seed, arm):
    rev = verify()
    assert seed in SEEDS and arm in ("J", "P")
    n = 512
    steps = 2048
    torch.manual_seed(seed)
    net = Frame(n, 32, seed, arm)
    initial = digest(*net.state_dict().values())
    pool = make(steps, n, seed + 700)
    g = torch.Generator().manual_seed(seed + 777)
    ends = torch.cat([torch.randperm(n, generator=g) for _ in range(4)])
    u, r = scale(pool)
    w = mass(n)
    dev = make(32, n, 71399)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0, foreach=False)
    curve = {}
    for k in range(steps + 1):
        if k:
            opt.zero_grad(set_to_none=True)
            j = int(ends[k - 1])
            x, q, a = factors(pool[k - 1 : k], u)
            z = net.encoder(x[:, : j + 1], a, j)
            out = net.decoder(z[:, 0], True)
            p, length = components(out, z, q, a, j, n, u, w, r)
            loss = n * (p + BETA * length)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.param_groups[0]["lr"] = 0.00005 + 0.00195 * 0.5 * (
                1 + math.cos(math.pi * k / steps)
            )
            opt.step()
        if k in (0, 512, 1024, 1536, 2048):
            curve[k] = assess(net, u, dev, k == steps)
            print(
                seed,
                arm,
                k,
                *[
                    round(curve[k][a], 4)
                    for a in ("length", "joint", "old", "recall", "false")
                ],
                flush=True,
            )
    with torch.no_grad():
        a = net.encoder.basis()
        b = net.decoder.basis()
        err = b.double() @ a.double() - torch.eye(n, dtype=torch.float64)
        frame = dict(
            rms_row_norm=float(err.square().sum(1).mean().sqrt()),
            spectral=float(torch.linalg.matrix_norm(err, ord=2)),
        )
    extra = probe_prefix(net, dev, u)
    ablated = None
    if arm == "J":
        net.point(True)
        ablated = assess(net, u, dev, True)
    emit(
        f"long-{seed}-{arm}.json",
        dict(
            seed=seed,
            arm=arm,
            steps=steps,
            initial=initial,
            unit=u,
            R=r,
            beta=BETA,
            train=digest(pool),
            panel=digest(dev),
            ends=digest(ends),
            commit=rev,
            final=digest(*net.state_dict().values()),
            curve=curve,
            extra=extra,
            without_attention=ablated,
            frame=frame,
            parameters=sum(p.numel() for p in net.parameters()),
        ),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
