import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import subprocess
import sys
import time
import torch
import numpy
from .model import Model
from .score import evaluate, capture, opanel
from .tape import training_tape, response, direct_loss

ROOT = Path(__file__).resolve().parents[1]
STEPS, WARM, BATCH = 2048, 128, 8
ARMS = ("price", "levels", "joint")
SEEDS = (873, 874)


def digest(streams):
    h = hashlib.sha256()
    for t in streams:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def identity():
    seal = ROOT / "release.json"
    raw = json.loads(seal.read_text())
    for name, sha in raw["files"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha:
            raise RuntimeError(name)
    if (
        numpy.__version__ != "2.3.3"
        or torch.__version__ != "2.8.0"
        or platform.python_version() != "3.13.18"
    ):
        raise RuntimeError("Use pinned CPU environment")
    return hashlib.sha256(seal.read_bytes()).hexdigest()


def lr(step):
    f = min(1.0, step / 64)
    return f * (0.0001 + 0.0014 * 0.5 * (1 + math.cos(math.pi * max(0, step - 64) / (STEPS - 64))))


def norm(x):
    return math.sqrt(sum(float(t.square().sum()) for t in x))


def dot(a, b):
    return sum(float((x * y).sum()) for x, y in zip(a, b))


def gram(a, b):
    return dot(a, b) / max(norm(a) * norm(b), 1e-30)


def gradients(loss, params):
    return torch.autograd.grad(loss, params, retain_graph=True)


def losses(model, x, targets, alpha, beta):
    m = model.joint.matrices()
    flat = x.flatten(0, 1)
    c = model.encode(flat, m)
    y = model.decode(c, m)
    p = direct_loss(y, flat)
    # Value is always c. Only the path from Ls to the encoder receives alpha.
    a = model.aux(c.detach() + alpha * (c - c.detach())).reshape_as(targets)
    s = (a - targets).square().mean()
    # I has no head/decoder gradient. The ordinary S regression is identical for all heads.
    z = torch.nn.functional.linear(c, model.aux.weight.detach()).reshape_as(targets)
    inter = (response(z) - response(targets)).square().mean()
    return p, s, inter, c


def audit(model, p, i, c, targets, params):
    # Unweighted level gradient, independent of the arm's routing coefficient.
    s = (model.aux(c).reshape_as(targets) - targets).square().mean()
    gp, gs, gi = [gradients(t, params) for t in (p, s, i)]
    return gp, gs, gi


def calibrate(obs):
    med = statistics.median
    p = med(row[0] for row in obs)
    s = med(row[1] for row in obs)
    i = med(row[2] for row in obs)
    if min(p, s, i) <= 1e-12:
        raise RuntimeError("Degenerate calibration")
    r = s / i
    j = med(math.sqrt(b * b + (r * c) ** 2 + 2 * r * d) for _, b, c, d in obs)
    if not math.isfinite(j) or j <= 1e-12:
        raise RuntimeError("Degenerate joint gradient")
    return {
        "price": (0.0, 0.0),
        "levels": (0.25 * p / s, 0.0),
        "joint": (0.25 * p / j, 0.25 * p * r / j),
    }


def init(seed):
    torch.manual_seed(seed)
    model = Model()
    enc, dec, aux = model.groups()
    opt = torch.optim.AdamW([*enc, *dec, *aux], lr=lr(1), weight_decay=0.01, foreach=False)
    return model, opt


@torch.no_grad()
def monitor(model):
    x, t = training_tape(1, 128, 809)
    x = x.flatten(0, 2)
    m = model.joint.matrices()
    c = model.encode(x, m)
    y = model.decode(c, m)
    pred = model.aux(c).view_as(t[0])
    power = response(t[0]).square().mean()
    return dict(
        price=float(direct_loss(y, x)),
        levels=float((pred - t[0]).square().mean()),
        joint=float((response(pred) - response(t[0])).square().mean() / power),
    )


def train(seed, arm, out):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError((arm, seed))
    out.mkdir(exist_ok=False, parents=True)
    started = time.monotonic()
    model, opt = init(seed)
    params, decoder, head = model.groups()
    init_hash = digest(model.parameters())
    data, targets = training_tape(STEPS, BATCH, seed + 1820)
    data_hash = digest((data, targets))
    calibration = []
    curves = []
    screen = {0: monitor(model)}
    alpha = beta = 0.0
    for step, (x, t) in enumerate(zip(data, targets), 1):
        opt.param_groups[0]["lr"] = lr(step)
        opt.zero_grad(set_to_none=True)
        p, s, i, c = losses(model, x, t, alpha, beta)
        measure = step in {1, 129, 256, 512, 1024, 1536, 2048} or step % 16 == 0 and step <= 128
        if measure:
            gp, gs, gi = audit(model, p, i, c, t, params)
            np, ns, ni = map(norm, (gp, gs, gi))
            if step % 16 == 0 and step <= 128:
                calibration.append((np, ns, ni, dot(gs, gi)))
            before = [w.detach().clone() for w in params]
        (p + s + beta * i).backward()
        if measure:
            expected = [a + alpha * b + beta * d for a, b, d in zip(gp, gs, gi)]
            mismatch = norm([g - w.grad for g, w in zip(expected, params)]) / max(
                norm(expected), 1e-12
            )
            if mismatch > 2e-4:
                raise ValueError(f"gradient mismatch {mismatch}")
        for g in (params, decoder, head):
            torch.nn.utils.clip_grad_norm_(g, 1.0, error_if_nonfinite=True)
        opt.step()
        if measure:
            with torch.no_grad():
                delta = [w - b for w, b in zip(params, before)]
            curves.append(
                dict(
                    step=step,
                    p=float(p.detach()),
                    s=float(s.detach()),
                    i=float(i.detach()),
                    raw=[np, ns, ni],
                    weighted=[np, alpha * ns, beta * ni],
                    cos_ps=gram(gp, gs),
                    cos_pi=gram(gp, gi),
                    actual_step_dot_p=dot(gp, delta),
                    mismatch=mismatch,
                )
            )
        if step == WARM:
            fixed = calibrate(calibration)
            warm_hash = digest(model.parameters())
            alpha, beta = fixed[arm]
        if step in (128, 256, 512, 1024, 1536, 2048):
            screen[step] = monitor(model)
            print(
                seed,
                arm,
                step,
                "batch P S I",
                *(round(curves[-1][k], 6) for k in ("p", "s", "i")),
                "seconds",
                round(time.monotonic() - started, 2),
                flush=True,
            )
    stats, arrays = evaluate(model)
    q = capture(model, opanel()[1][:8])
    info = dict(
        arm=arm,
        seed=seed,
        steps=STEPS,
        preflight=calibration,
        fixed=fixed,
        init=init_hash,
        tape=data_hash,
        warm=warm_hash,
        final=digest(model.parameters()),
        audit=curves,
        independent_monitor=screen,
        elapsed=time.monotonic() - started,
        metrics=stats,
        parameters=[sum(w.numel() for w in g) for g in (params, decoder, head)],
        seal=identity(),
        replay=digest(q),
    )
    (out / "metrics.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scores": arrays,
            "seed": seed,
            "step": STEPS,
            "arm": arm,
        },
        out / "last.pt",
    )
    subprocess.run([sys.executable, "-m", "src.run", "replay", str(out)], check=True)


def replay(out):
    info = json.loads((out / "metrics.json").read_text())
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    model, opt = init(info["seed"])
    model.load_state_dict(ck["model"], strict=True)
    opt.load_state_dict(ck["optimizer"])
    assert info["seal"] == identity() and digest(model.parameters()) == info["final"]
    assert all(int(v["step"]) == STEPS for v in opt.state.values())
    assert digest(capture(model, opanel()[1][:8])) == info["replay"]
    vals, arrays = evaluate(model)
    assert info["metrics"] == vals
    for name, a in arrays.items():
        torch.testing.assert_close(ck["scores"][name], a, rtol=0, atol=0)
    print("Clean replay passed", out.name, flush=True)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=("train", "replay"))
    a.add_argument("out", type=Path)
    a.add_argument("--seed", type=int)
    a.add_argument("--arm", choices=ARMS)
    opt = a.parse_args()
    identity()
    if opt.mode == "train":
        train(opt.seed, opt.arm, opt.out)
    else:
        replay(opt.out)


if __name__ == "__main__":
    main()
