"""32-bar synthetic screen, no external training examples or checkpoints."""

import sys, hashlib, math, time
from pathlib import Path
from statistics import median
import torch
from base import ROOT, ensure, sha, save, digest
from network import Screen
from paths import batch
from objective import audit, terms, twins, price, ARMS
from evaluate import evaluate, twins_test, shared_test


def fingerprint(net):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def mix(i):
    return torch.cat([batch(16, 700000 + i)[0], twins(1000000 + i)])


def calibration(net):
    # The same triage rule for every active loss. No model or optimizer updates.
    logs = {k: [audit(net, mix(30000 + i), k) for i in range(8)] for k in "SBUJ"}
    w = {
        k: 1 / (3 * median(t["relation"] / t["price"] for t in v))
        for k, v in logs.items()
    }
    return dict(weights=dict(P=0.0, **w), logs=logs)


def check(net):
    return dict(
        metrics=evaluate(net, True), twins=twins_test(net), shared=shared_test(net)
    )


def main(seed, arm, dst):
    ensure(
        seed in (873, 874) and arm in ARMS and not dst.exists(),
        "run identity or output",
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    net = Screen()
    r = dict(
        seed=seed,
        arm=arm,
        release=sha(ROOT / "release.json"),
        initial=fingerprint(net),
        params=sum(p.numel() for p in net.parameters()),
        trace={},
    )
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.001, weight_decay=0.01, foreach=False
    )
    data = hashlib.sha256()
    started = time.perf_counter()
    for i in range(1, 3073):
        j = i - 2048
        if j == 1:
            r.update(
                parent_data=data.hexdigest(),
                parent=fingerprint(net),
                prior=check(net),
                calibration=calibration(net),
            )
            weight = r["calibration"]["weights"][arm]
            r.update(weight=weight, calibration_sha=digest(r["calibration"]))
        if j <= 0:
            lr = 0.001 * (0.55 + 0.45 * math.cos(math.pi * i / 2048))
            x, t = batch(16, i)
            data.update(x.numpy().tobytes())
            data.update(t.numpy().tobytes())
        else:
            lr = 0.0002 * (0.55 + 0.45 * math.cos(math.pi * j / 1024))
            x = mix(j)
            data.update(x.numpy().tobytes())
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        if j <= 0:
            loss = price(net(x)[0], x)
        else:
            a, b = terms(net, x, arm)
            loss = (a + weight * b) if weight else a
        loss.backward()
        for group in net.groups():
            torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)
        opt.step()
        if i % 256 == 0:
            print(seed, arm, i, float(loss.detach()), flush=True)
        if j > 0 and j in (64, 256, 512, 1024):
            t = audit(net, mix(32000), arm)
            t.update(relative=weight * t["relation"] / t["price"])
            r["trace"][j] = dict(audit=t, **check(net))
    r.update(
        data=data.hexdigest(),
        end=fingerprint(net),
        seconds=time.perf_counter() - started,
    )
    save(dst, r)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
