"""Calibrate fresh readers on stored summaries only. No real data accepted."""

import argparse
import hashlib
import json
import math
import torch
import numpy as np
from .net import Memory, features
from .candles import C, ROOT
from .facts import losses, tensor_batch, revision, structure, pairing
from .evidence import version, save, sha, simple_controls, pair_summary, balanced


def identity(m):
    dig = hashlib.sha256()
    for key, val in sorted(m.state_dict().items()):
        dig.update(key.encode())
        dig.update(val.detach().cpu().numpy().tobytes())
    return dig.hexdigest()


def init(seed, arm):
    torch.manual_seed(seed)
    return Memory(arm)


def fit(seed, arm, out):
    m = init(seed, arm)
    start = identity(m)
    g = torch.Generator().manual_seed(C["train_seed"])
    opt = torch.optim.AdamW(
        m.parameters(), lr=C["lr"], weight_decay=C["decay"], foreach=False
    )
    dig = hashlib.sha256()
    history = []
    norms = []
    for i in range(C["steps"]):
        step = i + 1
        warm = C["warmup"]
        rate = (
            step / warm
            if step <= warm
            else 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (C["steps"] - warm))
        )
        opt.param_groups[0]["lr"] = rate * C["lr"]
        opt.zero_grad(set_to_none=True)
        old, now = tensor_batch(g, C["batch"])
        dig.update(old.numpy().tobytes())
        dig.update(now.numpy().tobytes())
        loss, terms, sim = losses(m, old, now, i)
        if step in (1, C["steps"]):
            report = []
            params = tuple(m.record.parameters()) + tuple(m.summary.parameters())
            for term in terms:
                gs = torch.autograd.grad(
                    term, params, retain_graph=True, allow_unused=True
                )
                report.append(
                    [
                        sum(float(v.square().sum()) for v in group if v is not None)
                        ** 0.5
                        for group in [gs[:4], gs[4:]]
                    ]
                )
            norms.append(report)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), C["clip"], error_if_nonfinite=True
        )
        opt.step()
        history.append(
            [
                *terms.detach().tolist(),
                float(norm),
                float((0.5 + 0.5 * sim.detach().sign()).mean()),
            ]
        )
        if step % 224 == 0:
            print(seed, arm, step, "loss", round(float(loss.detach()), 5), flush=True)
    table = np.array(history)
    if not np.isfinite(table).all():
        raise ArithmeticError("nonfinite loss")
    report = dict(
        version=version(),
        seed=seed,
        arm=arm,
        initial=start,
        final=identity(m),
        steps=len(history),
        stream=dig.hexdigest(),
        first=table[:64].mean(0).tolist(),
        last=table[-64:].mean(0).tolist(),
        norms=norms,
        clip_rate=float(np.mean(table[:, 7] > C["clip"])),
    )
    torch.save(
        dict(
            state=m.state_dict(),
            optimizer=opt.state_dict(),
            report=report,
            history=torch.tensor(history),
        ),
        out / "final.pt",
    )
    save(out / "receipt.json", dict(report=report, sha256=sha(out / "final.pt")))


def turn(c):
    a = c.diff(dim=1)
    return ((a[:, :-1] > 0.5) & (a[:, 1:] < -0.5)).int() - (
        (a[:, :-1] < -0.5) & (a[:, 1:] > 0.5)
    ).int()


@torch.inference_mode()
def make(m, zero, seed, n):
    g = torch.Generator().manual_seed(seed)
    rows = {}

    def append(key, x):
        rows.setdefault(key, []).append(x.double().numpy())

    max_error = 0.0
    for i in range(n // C["phase"]):
        a, b = tensor_batch(g, C["phase"])
        ab = torch.cat([a, b])
        h, s, _, rec, p = m(ab)
        s0 = zero(ab)[1]
        ha, hb = h.chunk(2)
        err = (ha[:, 6:] - hb[:, 5:-1]).abs().max()
        max_error = max(max_error, float(err))
        ra, rb = rec.chunk(2)
        if not torch.equal(ra[:, 10:], rb[:, 9:-1]):
            raise ValueError("inverse instability")
        if h.half()[0].nbytes != 4096 or s.half()[0].nbytes != 512:
            raise ValueError("wire")
        for key, z in [("state", s), ("random", s0)]:
            u, v = z.flatten(1).chunk(2)
            append(key, v)
            append(key + "_change", v - u)
        pa, pb = p.chunk(2)
        true = b - b[:, :1, :1]
        # Floating reconstruction errors are measured after restoring each anchor.
        append("mae", (pb - true).abs().mean((1, 2)))
        append(
            "overlap",
            (pa[:, 1:] + a[:, :1, :1] - pb[:, :-1] - b[:, :1, :1]).abs().mean((1, 2)),
        )
        append(
            "last", (pb[:, -1, 3] - pb[:, -2, 3] - (b[:, -1, 3] - b[:, -2, 3])).abs()
        )
        append("gap", (rb[:, 1:, 0] - features(b)[:, 1:, 0]).abs().mean(1))
        append("shape", (rb[:, :, 1:] - features(b)[:, :, 1:]).abs().mean(1))
        actual = turn(b[:, :, 3])
        observed = turn(pb[:, :, 3])
        append(
            "turns",
            torch.stack(
                [
                    (actual != 0).sum(1),
                    (observed != 0).sum(1),
                    ((actual != 0) & (actual == observed)).sum(1),
                ],
                1,
            ),
        )
        append("a", a[:, :, 3])
        append("b", b[:, :, 3])
        append("pair", 0.5 + 0.5 * pairing(m, b, i)[1].sign())
    if max_error != 0.0:
        raise ValueError("content moved inside common support")
    arr = {key: np.concatenate(v) for key, v in rows.items()}
    arr["target"] = revision(arr["a"], arr["b"], C["unseen"])
    arr.update(simple_controls(arr["a"], arr["b"]))
    arr["other"] = structure(arr["b"])
    return arr


def linear(x, y, other, center=False):
    a = x.mean(0) if center else 0.0
    b = y.mean(0) if center else 0.0
    scale = x.std(0, ddof=1)
    scale[scale < 1e-8] = 1
    u = (x - a) / scale
    w = np.linalg.solve(
        u.T @ u + np.eye(x.shape[1]) * len(x) * C["ridge"], u.T @ (y - b)
    )
    return (other - a) / scale @ w + b


def stats(y, x):
    tie = y == 0
    return dict(
        direction=balanced(y, x),
        mae=float(np.abs(x - y).mean()),
        skill=float(1.0 - np.sum((x - y) ** 2) / np.sum(y**2)),
        same_half=float(np.mean(np.abs(x[tie]) < 0.5)),
        same_one=float(np.mean(np.abs(x[tie]) < 1.0)),
        changed_action=float(np.mean(((x * y > 0) & (np.abs(x) >= 0.5))[~tie])),
    )


def fresh(a, b):
    # For the current-level test, the fitted reader sees two summary snapshots only.
    y = b["target"]
    rows = {"truth": y}
    for key in ["state_change", "random_change", "ratio", "exact_known", "step"]:
        rows[key] = linear(a[key], a["target"], b[key])
    rows["wrong"] = np.roll(rows["state_change"], len(y) // 2)
    for j, k in enumerate(C["scales"]):
        rows["known_" + str(k)] = b["exact_known"][:, j]
    other = {}
    for key in ["state", "random", "b"]:

        def split(t):
            return t.reshape(len(t), 256, 2).mean(-1) if key == "b" else t

        p = linear(split(a[key]), a["other"], split(b[key]), center=True)
        v = b["other"]
        other[key] = dict(
            first=balanced(v[:, 0], p[:, 0]),
            longest=float(np.abs(v[:, 1] - p[:, 1]).mean()),
            entries=float(np.abs(v[:, 2] - p[:, 2]).mean()),
        )
    count, pred, correct = b["turns"].sum(0)
    data = {k: float(b[k].mean()) for k in ["mae", "overlap", "last", "gap", "pair"]}
    data.update(
        body_upper_lower=b["shape"].mean(0).tolist(),
        precision=float(correct / pred),
        recall=float(correct / count),
        turns=int(count),
    )
    return rows, dict(
        scores={key: stats(y, val) for key, val in rows.items() if key != "truth"},
        support=pair_summary(y),
        independent_questions=other,
        record=data,
        panel=hashlib.sha256(b["b"].tobytes()).hexdigest(),
    )


@torch.inference_mode()
def replay(seed, arm, out):
    meta = json.loads((out / "receipt.json").read_text())
    report = meta["report"]
    if report["version"] != version() or sha(out / "final.pt") != meta["sha256"]:
        raise ValueError("version")
    state = torch.load(out / "final.pt", weights_only=True, map_location="cpu")
    if (seed, arm) != (report["seed"], report["arm"]) or report != state["report"]:
        raise ValueError("parent")
    m = init(seed, arm).eval()
    zero = init(seed, arm).eval()
    if identity(zero) != report["initial"]:
        raise ValueError("starting state")
    m.load_state_dict(state["state"], strict=True)
    opt = torch.optim.AdamW(m.parameters(), foreach=False)
    opt.load_state_dict(state["optimizer"])
    if identity(m) != report["final"] or any(
        int(s["step"]) != C["steps"] for s in opt.state.values()
    ):
        raise ValueError("replay")
    flat = m(torch.zeros(1, 512, 4))[4]
    if flat.abs().max() != 0:
        raise ValueError("false variation")
    a = make(m, zero, C["bank_seed"], C["bank"])
    b = make(m, zero, C["eval_seed"], C["test"])
    rows, result = fresh(a, b)
    with (out / "rows.npz").open("xb") as fp:
        np.savez_compressed(fp, **rows)
    result.update(
        receipt=meta,
        rows=sha(out / "rows.npz"),
        common_positions=506,
        inverse_positions=502,
        common_exact=True,
        flat_change=0.0,
    )
    save(out / "verified.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["fit", "replay"])
    parser.add_argument("seed", type=int, choices=C["seeds"])
    parser.add_argument("arm", choices=C["arms"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    version()
    folder = ROOT / "runs" / f"{args.seed}-{args.arm}"
    if args.job == "fit":
        folder.mkdir(exist_ok=False)
        fit(args.seed, args.arm, folder)
    else:
        replay(args.seed, args.arm, folder)


if __name__ == "__main__":
    main()
