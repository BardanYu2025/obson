"""All training and probe inputs are generated locally. No checkpoints are imported."""

import sys
import hashlib
import math
from pathlib import Path
from statistics import median
import torch
from base import ROOT, ensure, sha, save, digest
from network import Screen
from paths import batch
from objective import audit, tasks
from evaluate import evaluate

COUNT = 16
STEPS = 2048
ARMS = (
    "SD0",
    "MD0",
    "SU0",
    "MU0",
    "SF0",
    "MF0",
    *(x + y + z for x in "SM" for y in "NP" for z in "01"),
)


def fingerprint(net):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def calibration(net):
    # Same initialized encoder and parent-enabled decoder, before any update in ANY group.
    logs = [audit(net, batch(COUNT, 5000 + i), "SP1") for i in range(8)]
    weights = [1.0] + [
        1 / (6 * median(v["norms"][i] / v["norms"][0] for v in logs))
        for i in range(1, 4)
    ]
    return dict(weights=weights, log=logs)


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
    w = r["calibration"]["weights"][: 1 if arm[1] in "DU" else 4]
    if len(w) == 4 and arm[-1] == "0":
        w[2:] = [0.0, 0.0]
    r.update(weights=w, start=evaluate(net, arm, False))
    data = hashlib.sha256()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.001, weight_decay=0.01, foreach=False
    )
    sums = torch.zeros(len(w))
    for i in range(1, STEPS + 1):
        opt.param_groups[0]["lr"] = 0.001 * (
            0.55 + 0.45 * math.cos(math.pi * i / STEPS)
        )
        b = batch(COUNT, i)
        data.update(b[0].numpy().tobytes())
        data.update(b[2].numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        terms = tasks(net, b, arm)
        loss = sum(a * t for a, t in zip(w, terms, strict=True))
        loss.backward()
        for group in net.groups():
            torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)
        opt.step()
        sums += torch.stack(terms).detach()
        if i % 128 == 0:
            record = dict(loss=(sums / 128).tolist())
            sums.zero_()
            if i in (256, 1024, STEPS):
                record.update(
                    metrics=evaluate(net, arm, i == STEPS),
                    diagnostic=audit(net, batch(32, 6000), arm),
                )
            r["trace"][i] = record
            print(seed, arm, i, record["loss"], flush=True)
    r.update(
        data=data.hexdigest(),
        end=fingerprint(net),
        calibration_sha=digest(r["calibration"]),
    )
    save(dst, r)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
