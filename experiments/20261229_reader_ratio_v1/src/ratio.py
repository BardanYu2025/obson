"""Single budget stress on sealed synthetic weights. Never reads market data."""

import json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from checks import ROOT, seal, sha, ensure
from trial import walk, label, inputs, serialize, N
from model import Model, CONTENT
from measure import Axis
from probe import boards, compose, fit, parts, bottleneck


def stress(seed):
    q = walk(4096, seed + 218193)
    gen = torch.Generator().manual_seed(900000 + seed)
    # Price shocks; all O/H/L/C of a bar are moved together, not inverted.
    jumps = torch.randint(-6, 7, (len(q), N), generator=gen) * (
        torch.rand((len(q), N), generator=gen) < 0.40
    )
    jumps[:, 0] = 0
    return q + jumps.cumsum(1)[..., None]


@torch.no_grad()
def save_record(net, m, q):
    return serialize(
        torch.cat(
            [
                net.record(
                    100 * torch.exp(a.double() / 1e4), torch.full((len(a),), N), m
                )
                for a in q.split(128)
            ]
        )
    )


@torch.no_grad()
def synthetic_records(folder, seed):
    cfg = json.loads((ROOT / "configs/assets.json").read_text())

    def load(kind, f):
        d = f"{kind}-{seed}"
        p = folder / d / f
        ensure(sha(p) == cfg[d][f], "unknown synthetic checkpoint")
        return torch.load(p, weights_only=True, map_location="cpu")

    net = Model()
    net.load_state_dict(load("level", "parent.pt"))
    net.eval()
    q = dict(
        fit=walk(4096, seed + 30000), test=walk(4096, seed + 40000), shock=stress(seed)
    )
    x = {k: inputs(row)[0] for k, row in q.items()}
    m = net.joint.matrices()
    base = {k: save_record(net, m, row)[:, 3:] for k, row in q.items()}
    raw = {
        k: torch.nn.functional.pad(v.flatten(1), (0, CONTENT - 4 * N))
        for k, v in x.items()
    }
    bank = {"native": base, "raw": raw}
    for name in ["fixed", "shuffled", "ordered", "raw_ordered", "innovation"]:
        ref = "raw" if name == "raw_ordered" else "level"
        data = load(ref, "ordered.pt" if name == "raw_ordered" else name + ".pt")
        mod = Axis()
        mod.load_state_dict(data["weights"])
        mats = mod.matrices()
        bank[name] = {
            k: serialize(Axis.write((v - data["avg"]) / data["rms"], mats))
            for k, v in (raw if ref == "raw" else base).items()
        }
    return q, x, bank


def ratio(real):
    return round(real * CONTENT / 4093)


def ci(delta, seed):
    return np.quantile(
        np.random.default_rng(seed + 880000).choice(delta, (2000, len(delta))).mean(1),
        [0.025, 0.975],
    ).tolist()


def run(seed, folder):
    release = seal()
    ensure(seed in (1811, 1812), "seed")
    torch.set_num_threads(1)
    q, x, bank = synthetic_records(folder, seed)
    truth = {k: label(v) for k, v in q.items()}
    bridge = json.loads((ROOT / "configs/bridge.json").read_text())[str(seed)]
    report = dict(release=release, seed=seed, sizes={})
    for n in [4096, ratio(2048), ratio(6144), ratio(9901)]:
        print(seed, n, flush=True)
        r = {}
        y = truth["fit"][:n]
        for name, z in bank.items():
            a = z["fit"][:n]
            test = torch.cat([z[k] for k in ["test", "shock"]])
            linear = fit(a, y.flatten(1), test).reshape(-1, 4, 4)
            point = compose(fit(a, parts(x["fit"][:n]), test))
            learned = bottleneck(a, y, test, seed)
            r[name] = {}
            for i, k in enumerate(("test", "shock")):
                check = boards(truth[k])
                vectors = {}
                values = {}
                for key, v in dict(linear=linear, composed=point, **learned).items():
                    values[key], w = check(v[i * 4096 : (i + 1) * 4096])
                    vectors[key] = w.numpy()
                    if n == 4096:
                        ensure(values[key] == bridge[name][k][key], "bridge " + key)
                diffs = {}
                for key in ("mean", "linear"):
                    d = vectors["min"] - vectors[key]
                    diffs[key] = {"diff": float(d.mean()), "ci": ci(d, seed)}
                passed = (
                    all(u["diff"] >= 0.05 and u["ci"][0] > 0 for u in diffs.values())
                    and min(
                        values["min"][t] - values["mean"][t]
                        for t in ["balanced", "hit", "reject"]
                    )
                    >= -0.02
                )
                r[name][k] = {"metrics": values, "effects": diffs, "pass": bool(passed)}
        report["sizes"][n] = r
    report["gate"] = all(
        k["pass"] for k in report["sizes"][ratio(9901)]["ordered"].values()
    )
    print("primary", seed, report["gate"], flush=True)
    with (ROOT / "runs" / f"{seed}.json").open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    run(int(sys.argv[1]), Path(sys.argv[2]))
