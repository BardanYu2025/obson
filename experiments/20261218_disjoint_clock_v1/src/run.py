"""One bounded, predeclared set of synthetic runs. Never imports real inputs."""

import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .check import COUNT, dataset, evaluate, fixed, fscore
from .core import WEIGHT, Memory
from .stream import pair

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "screen"
ARMS = ("prior", "within", "between", "aligned", "disjoint", "stop")
SEEDS = (71, 72)
STEPS = 640


def checksum(f):
    with f.open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def verify():
    release = ROOT / "release.json"
    for name, h in json.loads(release.read_text())["files"].items():
        if checksum(ROOT / name) != h:
            raise ValueError(name)
    if torch.__version__.split("+")[0] != "2.8.0" or np.__version__ != "2.3.3":
        raise ValueError("dependency")
    return checksum(release)


def batch(rng, n=6):
    a, b, _ = pair(rng, n)
    mask = (rng.integers(2, size=(n, 64, 1)) == np.arange(8) // 4).reshape(n, 512)
    return (
        torch.tensor(a, dtype=torch.float32),
        torch.tensor(b, dtype=torch.float32),
        torch.from_numpy(mask),
    )


def fingerprint(model):
    return hashlib.sha256(
        b"".join(t.numpy().tobytes() for t in model.state_dict().values())
    ).hexdigest()


def gradients(terms, model):
    norms = []
    for t in terms:
        (g,) = torch.autograd.grad(
            t, model.stem.weight, retain_graph=True, allow_unused=True
        )
        norms.append(float(g.norm()) if g is not None else 0.0)
    return norms


def mask_batch(rng, n):
    # One bar of each consecutive pair, randomized independently by pair.
    phase = rng.integers(0, 2, size=(256, 1))
    return torch.from_numpy((phase == np.arange(2)).reshape(1, 512)).expand(n, -1)


def train(args):
    seed, arm = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 5100)
    model = Memory()
    start = time.monotonic()
    summary = {
        "seed": seed,
        "arm": arm,
        "initial": fingerprint(model),
        "parameters": sum(q.numel() for q in model.parameters()),
    }
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=0.01, foreach=False
    )
    rolling = True
    masks = np.random.default_rng(seed + 9650)
    frame = True
    data = dataset()
    zero, init = evaluate(model, rolling, data)
    model.train()
    stream = hashlib.sha256()
    trace = []
    audits = []
    for step in range(1, STEPS + 1):
        inputs = batch(rng)
        for t in inputs:
            stream.update(t.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        left = mask_batch(masks, len(inputs[0]))
        terms = model.objective(*inputs, rolling, frame, (arm, left))
        if step in (1, STEPS):
            norms = gradients(terms, model)
            if min(norms[:7]) <= 0 or norms[7] != 0:
                raise ValueError("gradient audit")
            audits.append(norms)
        # Diagnostic only: remove gradients of the two contrastive objectives.
        # Neither contrast has its own trainable parameters.
        if arm == "stop":
            terms = torch.stack(
                [q.detach() if i in (3, 6) else q for i, q in enumerate(terms)]
            )
        loss = terms @ terms.new_tensor(WEIGHT)
        if not torch.isfinite(loss):
            raise ValueError("loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for n, p in model.named_parameters() if not n.startswith("probe.")],
            1.0,
            error_if_nonfinite=True,
        )
        torch.nn.utils.clip_grad_norm_(
            model.probe.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        trace.append(terms.detach().tolist())
    final, raw = evaluate(model, rolling, data)
    summary.update(
        last=fingerprint(model),
        first64=np.mean(trace[:64], axis=0).tolist(),
        last64=np.mean(trace[-64:], axis=0).tolist(),
        seconds=time.monotonic() - start,
        initial_scores=zero,
        scores=final,
        stream=stream.hexdigest(),
        grad_norm_before_stop=audits,
    )
    tag = f"{seed}_{arm}"
    np.savez_compressed(
        OUT / (tag + ".npz"),
        loss=trace,
        **raw,
        **{"zero_" + k: v for k, v in init.items()},
    )
    print(tag, final, flush=True)
    return summary


def boot(v, w):
    if v.ndim == 3:
        sums = np.tensordot(w, v, axes=(1, 0))
        return (2 * sums[..., 0] / np.maximum(1, sums[..., 1])).mean(-1)
    return w @ v / len(v)


def compare_results(seed, items, extra):
    names = [a for a in ARMS]
    d = {}
    for k in names:
        with np.load(OUT / f"{seed}_{k}.npz", allow_pickle=False) as f:
            d[k] = dict(f)
    rng = np.random.default_rng(8188)
    w = {
        n: rng.multinomial(n, np.ones(n) / n, 4000).astype(float) for n in [COUNT, 768]
    }

    def interval(a, b, key, ref):
        def value(v):
            return fscore(v) if v.ndim == 3 else v.mean()

        x = d[a][key]
        y = d[b][key] if b else ref
        intervals = np.quantile(boot(x, w[len(x)]) - boot(y, w[len(x)]), [0.005, 0.995])
        return [float(value(x) - value(y)), *intervals.tolist()]

    comparisons = {}
    for a, b in [("disjoint", v) for v in ARMS if v != "disjoint"] + [
        ("within", "prior"),
        ("between", "prior"),
    ]:
        comparisons[a + "__" + b] = {
            k: interval(a, b, k, None)
            for k in (
                "direction",
                "amplitude",
                "structure_direction",
                "structure_amplitude",
                "stable",
                "hits",
                "process",
                "irregular",
                "decoded_range",
            )
        }
    end = "disjoint"
    comparisons["vs_zero"] = {
        k: interval(end, None, k, d[end]["zero_" + k])
        for k in (
            "stable",
            "structure_direction",
            "structure_amplitude",
            "process",
            "irregular",
        )
    }
    comparisons["vs_fixed_process"] = {
        k: interval(end, None, "process", v) for k, v in extra.items()
    }
    comparisons["vs_wrong"] = interval(end, None, "stable", d[end]["wrong"])
    values = items[end]["scores"]
    gate = {
        "detail": values["stable"] >= 0.50
        and values["four"] >= 192
        and comparisons["vs_wrong"][1] > 0.10,
        "broad": values["direction"] >= 0.90 and values["amplitude"] >= 0.80,
        "independent_structure": min(
            values["structure_direction"], values["structure_amplitude"]
        )
        >= 0.75
        and min(
            comparisons["vs_zero"][k][1]
            for k in ("structure_direction", "structure_amplitude")
        )
        > 0,
        "new_process": values["process"] >= 0.25
        and comparisons["vs_zero"]["process"][1] > 0,
    }
    gate["intervention"] = all(
        comparisons["disjoint__" + k]["process"][1] > 0
        for k in ("prior", "aligned", "stop")
    )
    gate["unequal"] = (
        values["irregular"] >= 0.25
        and comparisons["vs_zero"]["irregular"][1] > 0
        and comparisons["disjoint__prior"]["irregular"][1] > 0
    )
    return {
        "comparisons": comparisons,
        "gates": gate,
        "beating_fixed_process": all(
            v[1] > 0 for v in comparisons["vs_fixed_process"].values()
        ),
        "contrast_credit": comparisons["disjoint__stop"]["process"][1] > 0,
    }


def run():
    torch.set_num_threads(1)
    seal = verify()
    OUT.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    tasks = [(s, k) for s in SEEDS for k in ARMS]
    with ProcessPoolExecutor(5, mp_context=mp.get_context("spawn")) as pool:
        result = list(pool.map(train, tasks))
    base, extra = fixed(dataset())
    out = {
        "release": seal,
        "steps": STEPS,
        "synthetic_updates": len(tasks) * STEPS,
        "real_updates": 0,
        "baseline": base,
        "seeds": {},
    }
    for s in SEEDS:
        items = {a["arm"]: a for a in result if a["seed"] == s}
        for k in ("initial", "stream", "parameters"):
            if len({row[k] for row in items.values()}) != 1:
                raise ValueError(k)
        expected = json.loads((ROOT / "configs/source.json").read_text())["previous"][
            str(s)
        ]
        if any(items["prior"][k] != v for k, v in expected.items()):
            raise ValueError("previous control replay failed")
        if any(
            v["initial_scores"] != items["prior"]["initial_scores"]
            for v in items.values()
        ):
            raise ValueError("paired initialization failed")
        out["seeds"][s] = dict(runs=items, **compare_results(s, items, extra))
    out["research_gate"] = all(all(v["gates"].values()) for v in out["seeds"].values())
    out["seconds"] = time.monotonic() - start
    if verify() != seal:
        raise ValueError("modified")
    (OUT / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(out["research_gate"], out["seconds"], flush=True)


if __name__ == "__main__":
    run()
