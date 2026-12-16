"""One frozen diagnostic on discrete synthetic prices. No market data input."""

import argparse
import hashlib
import json
import torch
import numpy as np
from .candles import C, ROOT
from .utils import (
    version,
    save,
    identity,
    sha,
    init,
    linear,
    stats,
    tensor_batch,
    entries,
    revision,
    structure,
    pair_summary,
)
from .net import features, prices

ORIGIN = json.loads((ROOT / "configs/origin.json").read_text())
GRID = json.loads((ROOT / "configs/grid.json").read_text())


def observe(m, x):
    h = m.record(features(x)).half().float()
    approximate = prices(m.record.inverse(h))[:, :, 3]
    exact = x[:, :, 3] - x[:, :1, 0]

    def state(c):
        r = c[:, -1:]
        d = c - r if m.arm == "current" else c
        return m.summary(
            h, torch.asinh(d), torch.asinh(r / 8).expand_as(c), torch.ones_like(c)
        )[0].flatten(1)

    return state(exact), state(approximate), approximate


def panel(seed, n, tick, m, z):
    gen = torch.Generator().manual_seed(seed)
    data = {}

    def add(k, v):
        data.setdefault(k, []).append(v.double().numpy())

    for _ in range(n // 32):
        a, b = tensor_batch(gen, 32)
        x = torch.round(torch.cat([a, b]) / tick) * tick
        exact, approx, recon = observe(m, x)
        ref = observe(z, x)[0]
        c = x[:, :, 3]
        add("a", c[:32])
        add("b", c[32:])
        add("old", recon[:32])
        add("now", recon[32:])
        simple = (
            torch.asinh((c - c[:, -1:]).reshape(len(c), 256, 2).mean(2)).half().float()
        )
        for key, v in [
            ("direct", exact),
            ("replay", approx),
            ("random", ref),
            ("price", simple),
        ]:
            add(key, v[32:])
            add(key + "_diff", v[32:] - v[:32])
    d = {key: np.concatenate(v) for key, v in data.items()}
    d["y"] = revision(d["a"], d["b"], 3)
    d["known"] = np.column_stack([revision(d["a"], d["b"], k) for k in C["scales"]])
    d["other"] = np.column_stack(
        [entries(d["b"][:, :-1], d["b"][:, -1], 3), structure(d["b"])[:, 1:]]
    )
    # Each reconstructed path has a different anchor and potentially different small errors.
    d["recount"] = entries(d["now"][:, :-2], d["now"][:, -1], 3) - entries(
        d["old"][:, 1:-1], d["old"][:, -1], 3
    )
    return d


def compare(a, b):
    y = b["y"]
    rows = {}
    for k in ["direct", "replay", "price", "random"]:
        q = k + "_diff"
        rows[k] = linear(a[q], a["y"], b[q])
    rows["known"] = linear(a["known"], a["y"], b["known"])
    rows["swap"] = np.roll(rows["direct"], len(y) // 2)
    single = {}
    for k in ["direct", "replay", "price", "random"]:
        est = linear(a[k], a["other"], b[k], center=True)
        single[k] = np.abs(est - b["other"]).mean(0).tolist()
    d = dict(
        support=pair_summary(y),
        single_mae=single,
        scores={k: stats(y, x) for k, x in rows.items()},
        replay_count_change=int(np.sum(b["recount"] != y)),
        replay_sign_change=int(np.sum(np.sign(b["recount"]) != np.sign(y))),
        input=hashlib.sha256(b["b"].tobytes()).hexdigest(),
    )
    rows["target"] = y
    return d, rows


@torch.inference_mode()
def execute(seed, tick):
    v = version()
    dest = ROOT / "runs" / f"{seed}-{tick}"
    dest.mkdir(exist_ok=False)
    result = dict(version=v, tick=tick, seed=seed)
    scores = {}
    for arm in C["arms"]:
        name = str(seed) + "-" + arm
        f = ROOT / "runs" / "parents" / (name + ".pt")
        r = ORIGIN["parents"][name]
        if sha(f) != r["sha256"]:
            raise ValueError("checkpoint")
        state = torch.load(f, map_location="cpu", weights_only=True)
        if state["report"] != r["report"]:
            raise ValueError("receipt")
        m, z = init(seed, arm).eval(), init(seed, arm).eval()
        m.load_state_dict(state["state"], strict=True)
        if identity(m) != r["report"]["final"] or identity(z) != r["report"]["initial"]:
            raise ValueError("state")
        a = panel(GRID["calibration_seed"], C["bank"], tick, m, z)
        b = panel(GRID["replay_seed"], C["test"], tick, m, z)
        result[arm], rows = compare(a, b)
        scores.update({arm + "_" + k: x for k, x in rows.items()})
    if result["first"]["input"] != result["current"]["input"] or not np.array_equal(
        scores["first_target"], scores["current_target"]
    ):
        raise ValueError("exposure")
    with (dest / "rows.npz").open("xb") as fp:
        np.savez_compressed(fp, **scores)
    result["hash"] = sha(dest / "rows.npz")
    base = result["first"]["scores"]["direct"]
    s = result["current"]["scores"]
    p = s["direct"]
    support = result["current"]["support"]
    result["checks"] = dict(
        counts=min(support["up"], support["down"]) >= GRID["min_each"],
        signal=p["direction"] >= GRID["min_balanced"],
        cost=p["direction"] >= s["replay"]["direction"] - GRID["zero_tolerance"],
        advantage=p["direction"]
        >= max(base["direction"], s["random"]["direction"], s["price"]["direction"])
        + GRID["min_gain"],
        wrong=C["wrong"][0] <= s["swap"]["direction"] <= C["wrong"][1],
        nonflat=p["skill"] >= C["fit_rate"],
        stable=p["same_one"] >= C["min_stable"],
    )
    save(dest / "verified.json", result)
    print(seed, tick, result["checks"], flush=True)


def review():
    source = version()
    trials = {}
    for name in ["primary", "stress"]:
        trials[name] = {}
        for seed in C["seeds"]:
            path = ROOT / "runs" / f"{seed}-{GRID[name]}"
            r = json.loads((path / "verified.json").read_text())
            if (
                r["version"] != source
                or r["hash"] != sha(path / "rows.npz")
                or r["seed"] != seed
                or r["tick"] != GRID[name]
            ):
                raise ValueError("identity")
            trials[name][seed] = r
    primary = all(all(r["checks"].values()) for r in trials["primary"].values())
    save(ROOT / "runs" / "screen.json", dict(trials=trials, primary=primary))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["primary", "stress", "review"])
    p.add_argument("seed", type=int, nargs="?", choices=C["seeds"])
    args = p.parse_args()
    if args.mode == "review":
        review()
    else:
        execute(args.seed, GRID[args.mode])
