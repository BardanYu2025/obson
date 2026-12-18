"""Only artificial inputs. A/B symmetric vs asymmetric basis response."""

from pathlib import Path
import hashlib
import json
import copy
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from .body import Encoder, D
from .signal import tape, clean, select, challenge, losses, transfer

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/design.json").read_text())


def write(p, x):
    p.write_text(json.dumps(x, allow_nan=False, indent=2) + "\n")


def digest(model):
    sig = hashlib.sha256()
    for p in model.parameters():
        sig.update(p.detach().numpy().tobytes())
    return sig.hexdigest()


def serial(x):
    return x.half().float()


def margin(x):
    a, b, c = x.flatten(1).chunk(3)
    return F.cosine_similarity(a, b) - F.cosine_similarity(a, c)


def answers(r):
    a, b = r[:, 1:-1], r[:, 2:]
    return (a * b < 0) & (a.abs() > 0.25) & (b.abs() > 0.25), a.sign()


def ratios(a, b):
    return a.sum(1) / b.sum(1).clamp_min(1)


def assess(net, x):
    z = net(x, torch.ones_like(x[:, :, 0], dtype=torch.bool))
    y = net.read(serial(z))
    # Identity transform on the same pre-write, only for diagnosis.
    ref = net.read(z)
    true, dir = answers(x[:, :, 0])
    pred, sign = answers(y[:, :, 0])
    right = true & pred & (dir == sign)
    fp = pred & ~true
    equal = (x[:, 1:-1, 0] == 0) | (x[:, 2:, 0] == 0)
    dif = y - x
    p = dif[:, :, 0].cumsum(1)
    p0 = x[:, :, 0].cumsum(1)

    def ohlc(a):
        c = a[:, :, 0].cumsum(1)
        o = c + a[:, :, 1]
        return torch.stack(
            [o, torch.maximum(c, o) + a[:, :, 2], torch.minimum(c, o) - a[:, :, 3], c],
            2,
        )

    price = ohlc(y) - ohlc(x)
    return (
        dict(
            local_mse=dif.square().mean((1, 2)),
            return_mse=dif[:, :, 0].square().mean(1),
            wicks=dif[:, :, 2:].square().mean((1, 2)),
            ohlc_mae=price.abs().mean((1, 2)),
            path_mse=p.square().mean(1),
            zero_path_mse=p0.square().mean(1),
            fp16_read_mse=(y - ref).square().mean((1, 2)),
            recall=ratios(right, true),
            precision=ratios(right, pred),
            false=ratios(fp, ~true),
            flat=ratios(fp & equal, equal),
            invalid=(y[:, :, 2:] < 0).any(2).float().mean(1),
        ),
        right,
        true,
    )


def evaluate(net, final):
    net.eval()
    values = {}
    size = CFG["trials"] if final else 64
    for kind in ("trend", "power", "transfer") if final else ("trend", "power"):
        data = [
            t[:size]
            for t in challenge(
                CFG["trials"], 418710 if kind == "trend" else 418720, kind
            )
        ]
        if kind == "transfer":
            data = transfer(size)
        batches = []
        for a, b, c in zip(*[t.split(16) for t in data]):
            x = torch.cat([a, b, c])
            z = serial(net(x, torch.ones_like(x[:, :, 0], dtype=torch.bool)))
            h = net.invert(z)
            r = x[:, :, 0].reshape(len(x), 8, 64)
            rule = r.mean(2) if kind == "trend" else r.square().mean(2).sqrt()
            rule = rule - rule.mean(1, keepdim=True)
            batches.append(torch.stack([margin(y) for y in (z, h, x, rule)], 1))
        mat = torch.cat(batches)
        for label, arr in zip(("z", "neutral", "raw", "rule"), mat.T):
            values[kind + "_" + label] = (arr > 0).float() + 0.5 * (arr == 0)
            values[kind + "_margin_" + label] = arr
    paths = tape(CFG["trials"], 49308)[:size]
    sets = []
    for a in paths.split(16):
        result, right, true = assess(net, clean(a[:, :512]))
        old, new = clean(a[:, :512]), clean(a[:, 1:513])
        z = serial(
            net(torch.cat([old, new]), torch.ones(2 * len(a), 512, dtype=torch.bool))
        )
        before, after = z.chunk(2)
        pred = net.edge(net.metric.mult(after - before, True))
        target = torch.cat([old[:, 0], new[:, -1]], 1)
        result["delta_mse"] = (pred - target).square().mean(1)
        result["delta_zero"] = target.square().mean(1)

        if final:
            # Common interior covers tape indices 8..510 (503 centers).
            shared = true[:, 7:510]
            always = right[:, 7:510].clone()
            for i in range(1, 8):
                _, r, t = assess(net, clean(a[:, i : i + 512]))
                assert torch.equal(t[:, 7 - i : 510 - i], shared)
                always &= r[:, 7 - i : 510 - i]
            result["stable"] = ratios(always, shared)
        sets.append(result)
    values.update({k: torch.cat([s[k] for s in sets]) for k in sets[0]})
    assert all(torch.isfinite(t).all() for t in values.values())
    return {k: float(v.mean()) for k, v in values.items()}, {
        k: v.numpy() for k, v in values.items()
    }


def probe(net, x, m, w):
    parts = losses(net, x, m, False)
    params = [
        p
        for name, p in net.named_parameters()
        if not name.startswith(("reader", "metric", "edge", "unseen"))
    ]

    def grad(t):
        return torch.cat(
            [v.flatten() for v in torch.autograd.grad(t, params, retain_graph=True)]
        )

    a, b = grad(parts[:3] @ w[:3]), grad(parts[-1] * w[-1])
    return [float(a.norm()), float(b.norm()), float(F.cosine_similarity(a, b, dim=0))]


def fit(path, seed):
    torch.manual_seed(seed)
    first = Encoder()
    pair = [first, copy.deepcopy(first)]
    pair[1].metric.bend = True
    assert digest(pair[0]) == digest(pair[1])

    def main(net):
        return [
            p for name, p in net.named_parameters() if not name.startswith("metric.")
        ]

    opt = [
        torch.optim.AdamW(
            [
                {"params": main(net)},
                {"params": net.metric.parameters(), "lr": CFG["metric_lr"]},
            ],
            lr=CFG["lr"],
        )
        for net in pair
    ]
    w = torch.tensor(CFG["weights"])
    record = [
        dict(
            seed=seed,
            asymmetric=bool(a),
            guarded=True,
            initial=digest(net),
            params=sum(p.numel() for p in net.parameters()),
            curve={},
            grad={},
            elapsed=0.0,
        )
        for a, net in enumerate(pair)
    ]
    arrays = {}
    for step in range(CFG["steps"] + 1):
        batch = tape(CFG["batch"], seed * 10000 + step)
        mask = select(len(batch), 2090200 + step)
        for j, net in enumerate(pair):
            net.train()
            if step:
                start = time.perf_counter()
                opt[j].zero_grad(set_to_none=True)
                parts = losses(net, batch, mask, True)
                (parts @ w).backward()
                # Separate caps prevent competing through a shared clipping factor.
                grad_a = torch.nn.utils.clip_grad_norm_(
                    main(net), 1.0, error_if_nonfinite=True
                )
                grad_b = torch.nn.utils.clip_grad_norm_(
                    net.metric.parameters(), 1.0, error_if_nonfinite=True
                )
                opt[j].step()
                record[j]["elapsed"] += time.perf_counter() - start
                arrays.setdefault(f"loss_{j}", []).append(
                    parts.detach().tolist() + [float(grad_a), float(grad_b)]
                )
            if step in CFG["monitor"]:
                record[j]["grad"][step] = probe(net, batch, mask, w)
                with torch.no_grad():
                    out, values = evaluate(net, step == CFG["steps"])
                record[j]["curve"][step] = out
                if step in (0, CFG["steps"]):
                    arrays.update({f"{j}_{step}_{k}": a for k, a in values.items()})
                print(
                    seed,
                    j,
                    step,
                    [
                        round(out[k], 4)
                        for k in ["trend_z", "power_z", "recall", "false", "local_mse"]
                    ],
                    flush=True,
                )
    assert record[0]["curve"][0] == record[1]["curve"][0]
    for j, net in enumerate(pair):
        file = path / f"seed-{seed}-{j}.pt"
        torch.save(dict(net=net.state_dict(), opt=opt[j].state_dict()), file)
        restored = Encoder()
        restored.metric.bend = bool(j)
        checkpoint = torch.load(file, weights_only=True, map_location="cpu")
        restored.load_state_dict(checkpoint["net"])
        assert digest(net) == digest(restored)
        torch.testing.assert_close(
            losses(restored, batch, mask, True),
            losses(net, batch, mask, True),
            atol=0,
            rtol=0,
        )
        u = net.metric.u.detach()
        vals = torch.linalg.eigvalsh(u.T @ u)
        record[j].update(
            final=digest(net),
            saved=hashlib.sha256(file.read_bytes()).hexdigest(),
            gain_max=float((0.8 * net.metric.gain.detach().tanh()).abs().max()),
            linear_max_stretch=float(1 + 7 * vals.max() / (1 + vals.max())),
        )
        g = torch.Generator().manual_seed(295)
        h = torch.randn(32, D, generator=g)
        with torch.no_grad():
            z = net.metric.encode(h)
            record[j]["recovery_error_fp32"] = float(
                (net.invert(z) - h).norm() / h.norm()
            )
            record[j]["recovery_error_saved"] = float(
                (net.invert(serial(z)) - h).norm() / h.norm()
            )
    write(path / f"seed-{seed}.json", record)
    np.savez_compressed(path / f"seed-{seed}.npz", **arrays)


def run(path):
    path.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    for seed in CFG["seeds"]:
        fit(path, seed)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
