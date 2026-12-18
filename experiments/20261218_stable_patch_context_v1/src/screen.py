"""Only synthetic CPU tensors. No access to any market data."""

from pathlib import Path
import hashlib
import json
import sys
import copy
import numpy as np
import torch
from .encoder import Model
from .artificial import cases, hidden, wick, objectives

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/design.json").read_text())


def write(p, out):
    p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


def fp(x):
    return x.half().float()


def digest(net):
    h = hashlib.sha256()
    for p in net.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def compression(net, stable):
    # No training or validation observations. Retain the original readout.
    x, phase, q, _ = cases(512, 32, 78901)
    x = x[:, 1:513]
    m = hidden(x, q - 1)
    off = (phase + 1) % 8 if stable else phase * 0
    h = net(torch.cat([x, x]), torch.cat([m, torch.zeros_like(m)]), off.repeat(2))[
        0
    ].flatten(0, 1)
    mu = h.mean(0)
    _, v = torch.linalg.eigh((h - mu).T @ (h - mu))
    return mu, v[:, -16:]


def turn(pred):
    c = (pred[:, :, 3] * 4).round()
    return (c[:, 1:-1] > c[:, :-2]) & (c[:, 1:-1] > c[:, 2:]) | (
        c[:, 1:-1] < c[:, :-2]
    ) & (c[:, 1:-1] < c[:, 2:])


@torch.no_grad()
def score(net, stable, n, slides, groups):
    rows = []
    net.eval()
    mu, v = compression(net, stable)
    for g in range(groups):
        x, phase, q, k = cases(n, 1, 601100 + n + g, True)
        target = wick(x[:, q])
        truth = target[:, 0] > target[:, 1]
        data = []
        for shift in range(1, slides + 1):
            a = x[:, shift : shift + n]
            i = q - shift
            m = hidden(a, i)
            off = (phase + shift) % 8 if stable else phase * 0
            h, z, base = net(
                torch.cat([a, a]), torch.cat([m, torch.zeros_like(m)]), off.repeat(2)
            )
            blind, full = h.chunk(2)
            zz, wz = z.chunk(2)

            # Deliberate counterfactual pairs 0:4 and 4:8 differ only in the two
            # historical signals after masking. Wrong readout = exchanged history.
            def ok(out):
                return ((out[:, 0] > out[:, 1]) == truth).float()

            vals = net.read(fp(blind[:, i - 1]))
            main = ok(vals)
            root = ok(net.ask(fp(zz)))
            raw = net.price(fp(full))

            def project(a):
                return fp((a - mu) @ v) @ v.T + mu

            small = net.price(project(full))
            path = net.path(fp(wz))
            gt = x[:, n // 8, 3] > 0
            order = ((path[:, 2] > path[:, 5]) == gt).float()
            pk = k - shift - 1
            assert turn(a)[:, pk].all()
            pred = turn(raw)
            real = turn(a)
            # False positives over non-turn interiors and recall over all turns.
            rec = (pred & real).sum(1) / real.sum(1)
            false = (pred & ~real).sum(1) / (~real).sum(1)
            features = dict(
                bar=main,
                root=root,
                wrong=ok(vals.roll(4, 0)),
                local=ok(net.read(fp(base[:8, i - 1]))),
                paired_both=main * main.roll(4, 0),
                small=ok(net.read(project(blind[:, i - 1]))),
                order=order,
                peak=pred[:, pk].float(),
                recall=rec,
                false=false,
                mae=(raw - a).abs().mean((1, 2)),
                small_mae=(small - a).abs().mean((1, 2)),
                signed=vals[:, 0] - vals[:, 1],
            )
            if n == 1024:
                neutral = net(a, m, off, price=False)[0]
                features["no_bias"] = ok(net.read(fp(neutral[:, i - 1])))
            if n >= 1024:
                c = n - 512
                assert torch.equal(
                    a[:4, c:].masked_fill(m[:4, c:, None], 0),
                    a[4:, c:].masked_fill(m[4:, c:, None], 0),
                )
                short, sz, _ = net(a[:, c:], m[:, c:], (off + c) % 8 if stable else off)
                features["short"] = ok(net.read(fp(short[:, i - c - 1])))
                features["short_root"] = ok(net.ask(fp(sz)))
            data.append(torch.stack(list(features.values()), -1))
        rows.append(torch.stack(data))
    a = torch.cat(rows, 1)
    out = {name: float(a[:, :, i].mean()) for i, name in enumerate(features)}
    for key in ["bar", "root", "order", "peak"]:
        r = a[:, :, list(features).index(key)]
        out[key + "_always_right"] = float(r.amin(0).mean())
        out[key + "_always_wrong"] = float((1 - r.amax(0)).mean())
    s = a[:, :, list(features).index("signed")]
    out["signed_range"] = float((s.amax(0) - s.amin(0)).mean())
    return out, a.numpy(), list(features)


def smoke():
    torch.manual_seed(838)
    net = Model(384, 6)
    result = dict(
        parameters=sum(x.numel() for x in net.parameters()),
        patch_rank=int(torch.linalg.matrix_rank(net.patch.weight)),
    )
    for n in [512, 513, 1024]:
        net.zero_grad(set_to_none=True)
        loss = objectives(net, cases(n, 2, 121 + n), True)
        loss.mean().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in net.parameters()
        )
        result[n] = loss.detach().tolist()
    return result


def run(folder):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "smoke.json", smoke())
    weight = torch.tensor(PLAN["weights"])
    for seed in PLAN["seeds"]:
        torch.manual_seed(seed)
        first = Model()
        nets = [first, copy.deepcopy(first)]
        optim = [torch.optim.AdamW(net.parameters(), lr=PLAN["lr"]) for net in nets]
        initial = digest(first)
        assert digest(nets[1]) == initial
        logs = [[], []]
        checkpoints = [{}, {}]
        arrays = {}
        for step in range(PLAN["steps"] + 1):
            if step:
                n = PLAN["train_lengths"][(step - 1) % len(PLAN["train_lengths"])]
                case = cases(n, PLAN["batch"], seed * 10000 + step)
                for j, (net, opt) in enumerate(zip(nets, optim)):
                    net.train()
                    opt.zero_grad(set_to_none=True)
                    components = objectives(net, case, bool(j))
                    (weight @ components).backward()
                    norm = torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    logs[j].append(components.detach().tolist() + [float(norm)])
            if step in PLAN["monitor"]:
                for j, net in enumerate(nets):
                    item = {}
                    for n in PLAN["test_lengths"]:
                        final = step == PLAN["steps"]
                        report, values, names = score(
                            net, bool(j), n, 8 if final else 1, PLAN["groups"]
                        )
                        item[n] = report
                        if final:
                            arrays[f"a{j}_{n}"] = values
                            arrays[f"names_{n}"] = np.array(names)
                    checkpoints[j][step] = item
                    print(
                        seed,
                        j,
                        step,
                        [
                            (n, round(x["bar"], 3), round(x["root"], 3))
                            for n, x in item.items()
                        ],
                        flush=True,
                    )
        for j, (net, opt) in enumerate(zip(nets, optim)):
            state = folder / f"s{seed}-a{j}.pt"
            torch.save(dict(net=net.state_dict(), optimizer=opt.state_dict()), state)
            reload = Model()
            reload.load_state_dict(
                torch.load(state, map_location="cpu", weights_only=True)["net"]
            )
            assert digest(net) == digest(reload)
            torch.testing.assert_close(
                objectives(net, case, bool(j)),
                objectives(reload, case, bool(j)),
                atol=0,
                rtol=0,
            )
            write(
                folder / f"s{seed}-a{j}.json",
                dict(
                    initial=initial,
                    final=digest(net),
                    params=sum(p.numel() for p in net.parameters()),
                    rank=int(torch.linalg.matrix_rank(net.patch.weight)),
                    saved=hashlib.sha256(state.read_bytes()).hexdigest(),
                    stable=bool(j),
                    seed=seed,
                    curve=checkpoints[j],
                ),
            )
        np.savez_compressed(folder / f"s{seed}.npz", training=np.array(logs), **arrays)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
