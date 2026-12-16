"""Development at final step, with one matched initialization per seed."""

import time
import numpy as np
import torch
from . import legacy, order, metrics
from .identity import CFG, SOURCE, save
from .data import raw
from .encoding import integer, store, grid
from .panel import question, score as locate
from .train import ARMS, Pair


def swap_panels(runs, bars):
    result = {}
    for part in ("calibration", "development"):
        parents, _ = legacy.timeline(runs, bars, 1, part)
        for name, field in (("high", 1), ("low", 2)):
            panel, proof = legacy.select(bars, parents, field)
            if proof != SOURCE["previous_order"][part][name]:
                raise ValueError("swap panel")
            result[part, field] = panel
    return result


def rounded(x):
    v = x.detach().half().cpu().numpy()
    if not np.isfinite(v).all():
        raise ValueError("invalid saved vector")
    return v


@torch.inference_mode()
def swaps(model, bars, panels, device):
    report = {}
    files = {}
    for field, name in ((1, "high"), (2, "low")):
        pred = []
        for t in (512, 513, 639):
            for part in ("calibration", "development"):
                d = panels[part, field]
                obs = []
                for i in range(0, len(d["ix"]), 256):
                    off = d["ix"][i : i + 256, None]
                    q = integer(bars["x"][off + np.arange(t - 512, t), :4])
                    v = q.copy()
                    j = 254 - (t - 512)
                    v[:, j : j + 2, field] = q[:, j : j + 2, field][:, ::-1]
                    codes = store(np.stack([q, v], 1).reshape(-1, 512, 4))
                    for idx in range(0, len(codes), CFG["eval_batch"]):
                        z = model.read(
                            torch.from_numpy(codes[idx : idx + CFG["eval_batch"]]).to(
                                device
                            )
                        )[0]
                        obs.append(rounded(z))
                a = np.concatenate(obs).reshape(-1, 2, 256)
                if part == "calibration":
                    w = order.fit(a, d["y"])
                    files[f"{name}_{t}_reader"] = w
                else:
                    pred.append(order.predict(a, w))
                    files[f"{name}_{t}_equal"] = (a[:, 0] == a[:, 1]).all(1)
        matrix = np.stack(pred, 1)
        target = order.truth(d["y"])
        ok = matrix == target[:, None, :]
        files[name + "_targets"] = target
        files[name + "_answers"] = matrix
        report[name] = dict(
            n=len(ok),
            single=float(ok.mean()),
            six_correct=int(ok.all((1, 2)).sum()),
            flip=float((matrix[:, :, 0] != matrix[:, :, 1]).mean()),
        )
    return report, files


@torch.inference_mode()
def encode(model, device, f, bars, where, full):
    model.eval()
    rows = {}
    prices = []
    timing = 0.0
    formula = []

    def append(k, v):
        rows.setdefault(k, []).append(rounded(v))

    # CPU encodes the immutable whole windows before consulting any query address.
    for j in range(0, len(f["offset"]), 384):
        sl = slice(j, j + 384)
        q = integer(raw(bars, f["offset"][sl]))
        code = store(np.concatenate((q[:, :512], q[:, 1:])))
        early, now = np.split(code, 2)
        for i in range(0, len(q), CFG["eval_batch"]):
            sub = slice(i, i + CFG["eval_batch"])
            begin = time.monotonic()
            x = torch.from_numpy(now[sub]).to(device)
            z, h, _ = model.read(x)
            append("whole", z)
            timing += time.monotonic() - begin
            append("previous", model.read(torch.from_numpy(early[sub]).to(device))[0])
            if not full:
                continue
            starts = f["starts"][sl][sub]
            block = metrics.select(now[sub], starts)
            addr, _, _ = model.read(torch.from_numpy(block).to(device), 47)
            append("address", addr)
            append("time", addr[:, :128])
            append("activity", addr[:, 128:])
            shifted = metrics.select(now[sub], (starts + 203) % 407)
            append("shifted", model.read(torch.from_numpy(shifted).to(device), 47)[0])
            # The auxiliary position channel uses a full stored window and reader.
            predicted = model.reconstruct(x, model.conditioned(h, z))
            p = predicted.cpu().numpy()[:, :, [3, 1, 2, 0]]
            if not np.isfinite(p).all():
                raise ValueError("price")
            prices.append(np.rint(p).astype("i8"))
            actual = q[sub, 1:, :]
            tick = grid(actual)
            true = (actual - actual[:, :1, 3:4]) // tick[:, None, None]
            formula.append(abs(p - true).mean(1))
    detail = dict(forward_ms_per_window=timing * 1e3 / len(f["offset"]))
    if full:
        detail["relative_ohlc_grid_mae"] = np.concatenate(formula).mean(0).tolist()
    detail["bank_sha"] = metrics.archive(
        where, {k: np.concatenate(v) for k, v in rows.items()}
    )
    return detail, (np.concatenate(prices) if full else None)


def evaluate(pair, bars, panels, swaps_data, folder, review):
    if pair.step != CFG["updates"]:
        raise ValueError("terminal only")
    zero = Pair(pair.seed, pair.device, pair.alpha)
    if zero.initial != pair.initial:
        raise ValueError("unexpected paired initialization")
    models = dict(zip(ARMS, pair.models, strict=True))
    models["initial"] = zero.models[0]
    all_readers = {}
    groups = {}
    for name, model in models.items():
        prefix = f"{pair.seed}-{name}"
        print("Scoring", prefix, "whole / addressed / controls", flush=True)
        times = {}
        banks = {}
        detail = {}
        for key, p in [
            ("calibration", 1),
            ("development", 1),
            ("development", 5),
            ("development", 15),
        ]:
            f = panels[key, p]
            where = folder / f"{name}-{key}-{p}.npz"
            times[key + str(p)], price = encode(
                model, pair.device, f, bars, where, p == 1
            )
            banks[key, p] = metrics.reload_bank(where)
            if key == "development" and p == 1:
                auxiliary = {
                    s: question(price, f["starts"], int(s), 47, 59) for s in ("1", "-1")
                }
        cal, dev = panels["calibration", 1], panels["development", 1]
        a, b = banks["calibration", 1], banks["development", 1]
        # From this point the vector scores only see serialized FP16 banks and labels.
        search, ranks = metrics.rank_all(cal, dev, a, b)
        weights = metrics.readers(cal, a)
        all_readers.update({name + "_" + k: v for k, v in weights.items()})
        old = {
            str(p): metrics.read_old(
                weights, panels["development", p], banks["development", p]
            )
            for p in CFG["periods"]
        }
        local = {s: locate(dev[s], v, dev["block"]) for s, v in auxiliary.items()}
        swap, answers = swaps(model, bars, swaps_data, pair.device)
        detail.update(ranks)
        detail.update(answers)
        for label, bank in (("cal", a), ("dev", b)):
            for what in ("whole", "previous", "address"):
                detail[label + "_" + what] = bank[what]
        detail.update({"aux_" + s: v for s, v in auxiliary.items()})
        stamp = metrics.archive(review / f"{prefix}.npz", detail)
        groups[name] = dict(
            search=search, local=local, legacy=old, swap=swap, costs=times, detail=stamp
        )
    stamp = metrics.archive(folder / "readers.npz", all_readers)
    result = dict(
        seed=pair.seed,
        step=pair.step,
        groups=groups,
        initial=pair.initial,
        alpha=pair.alpha,
        elapsed=pair.elapsed,
        readers=stamp,
        gradients=pair.audit,
        verdict=metrics.seed_decision(pair.seed, groups),
    )
    metrics.archive(
        review / f"train-{pair.seed}.npz", dict(trace=np.asarray(pair.history))
    )
    save(review / f"score-{pair.seed}.json", result)
    return result
