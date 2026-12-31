"""Single-shot CPU screen. Generated candles only, no weight file or market reader."""

import sys
import hashlib
import math
import time
from pathlib import Path
from statistics import median
import torch
from base import ROOT, ensure, sha, save, digest
from network import Screen, ARMS
from paths import batch
from objective import audit, combined, tasks
from evaluate import evaluate

COUNT = 16
STEPS = 2048


def fingerprint(net):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def calibration(net):
    logs = [audit(net, batch(COUNT, 5000 + i)[0], "J") for i in range(8)]
    w = [1.0] + [
        1 / (6 * median(v["norms"][i] / v["norms"][0] for v in logs)) for i in (1, 2)
    ]
    return dict(weights=w, log=logs)


def setting(cal, arm):
    p, a, b = cal["weights"]
    return [p, 0 if arm == "D" else a, 0 if arm in ("D", "E") else b]


def main(seed, arm, dst):
    ensure(
        seed in (873, 874) and arm in ARMS and not dst.exists(), "arm or existing file"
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
        calibration=calibration(net),
        trace={},
    )
    w = setting(r["calibration"], arm)
    r.update(weights=w, start=evaluate(net, arm, False))
    data = hashlib.sha256()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.001, weight_decay=0.01, foreach=False
    )
    sums = torch.zeros(3)
    elapsed = 0.0
    for i in range(1, STEPS + 1):
        start = time.perf_counter()
        opt.param_groups[0]["lr"] = 0.001 * (
            0.55 + 0.45 * math.cos(math.pi * i / STEPS)
        )
        x, t = batch(COUNT, i)
        data.update(x.numpy().tobytes())
        data.update(t.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        terms = tasks(net, x, arm)
        combined(terms, w).backward()
        if i == 1:
            r["active"] = sum(p.numel() for p in net.parameters() if p.grad is not None)
        for group in net.groups():
            torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)
        opt.step()
        sums += torch.stack(terms).detach()
        elapsed += time.perf_counter() - start
        if i % 128 == 0:
            record = dict(loss=(sums / 128).tolist())
            sums.zero_()
            if i in (256, 1024, STEPS):
                record.update(
                    metrics=evaluate(net, arm, i == STEPS),
                    diagnostic=audit(net, batch(32, 6000)[0], arm),
                )
            r["trace"][i] = record
            print(seed, arm, i, record["loss"], flush=True)
    r.update(
        data=data.hexdigest(),
        end=fingerprint(net),
        calibration_sha=digest(r["calibration"]),
        update_seconds=elapsed,
    )
    save(dst, r)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
