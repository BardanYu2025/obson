import sys, time, hashlib, math
from pathlib import Path
import torch
from base import ROOT, ensure, save, sha, read
from paths import raw, tape
from progressive import Record, ARMS, restore, objective
from evaluate import paired, simple, inspect, measure


def bank(net, arm, x):
    if arm == "R":
        return x.flatten(1)
    return torch.cat([net(v)[1] for v in x.split(128)])


def main(parent, out, seed, arm, steps=1536, smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    ensure(
        (steps == 1536 or smoke)
        and arm in ARMS
        and seed in [873, 874]
        and not out.exists(),
        "identity",
    )
    start = time.perf_counter()
    net = restore(parent, seed)
    mats = net.joint.matrices()
    cal = raw(tape(2048 if not smoke else 256, 460000))
    chart = raw(tape(512 if not smoke else 24, 460001))
    quiz = paired(256 if not smoke else 6, 460002)
    model = Record(bank(net, arm, cal), arm)
    opt = torch.optim.AdamW(
        [dict(params=[model.basis, model.skew]), dict(params=[model.log_step])],
        weight_decay=0,
        foreach=False,
    )
    r = dict(
        seed=seed,
        arm=arm,
        release=sha(ROOT / "release.json"),
        smoke=smoke,
        parent=read(ROOT / "configs/parents.json")[str(seed)]["checkpoint"],
        trace={},
        params=sum(p.numel() for p in model.parameters()),
        steps=steps,
        initial=hashlib.sha256(
            b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())
        ).hexdigest(),
    )
    r["simple"] = {
        k: measure(chart[..., 3], chart[..., 3], v)
        for k, v in simple(cal, chart).items()
    }
    data = hashlib.sha256()
    for i in range(steps + 1):
        if i:
            x = raw(tape(32, 470000 + i))
            data.update(x.numpy().tobytes())
            z = bank(net, arm, x)
            rate = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * i / steps))
            for a, lr in zip(opt.param_groups, (0.00035, 0.003)):
                a["lr"] = lr * rate
            opt.zero_grad(set_to_none=True)
            loss = objective(net, model, z, x, mats)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        if i in [0, 128, 512, 1024, steps]:
            score = inspect(net, model, chart, mats, quiz, i == steps)
            if i:
                score.update(loss=float(loss.detach()), grad=float(grad))
            r["trace"][i] = score
            print(
                seed,
                arm,
                i,
                score["proof"]["16"]["coverage"],
                score["full_error"],
                flush=True,
            )
    ensure(not any(t.grad is not None for t in net.parameters()), "frozen")
    r.update(data=data.hexdigest(), seconds=time.perf_counter() - start)
    save(out, r)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
