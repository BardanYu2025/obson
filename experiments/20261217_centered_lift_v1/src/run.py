"""Recreate sealed synthetic states only. No learning or selection on test labels."""

import argparse
import json
import numpy as np
import torch
from .market import ROOT, digest
from .lift import Screen, reflection
from .relative import relative, restore
from .replay import trial
from .questions import parts, bands, cosine, answer, frames
from .synthetic import TASKS
from .score import paired

SUPPORT = 32
TEST = 384


@torch.no_grad()
def score_batch(x, memory):
    if memory is None:
        a = np.arcsinh(x).reshape(len(x), -1)
        baseline = bands(x)
        return dict(
            raw=np.stack([cosine(a), *map(cosine, parts(a))]),
            bands=np.stack(
                [cosine(np.concatenate(baseline, 1)), *map(cosine, baseline)]
            ),
        )
    chunks = []
    for start in range(0, len(x), 112):
        v = torch.from_numpy(x[start : start + 112])
        z = memory(v)
        back = memory.inverse(z)
        if (
            not torch.isfinite(z).all()
            or not torch.isfinite(back).all()
            or (back - v).abs().max() >= 1e-8
        ):
            raise ArithmeticError("irreversible")
        # Retrieval crosses a single byte string per example. No frozen activations.
        a = np.frombuffer(z.numpy().tobytes(), dtype="<f8").reshape(-1, 2048)
        chunks.append(a)
    saved = np.concatenate(chunks)
    return dict(model=np.stack([cosine(saved), *map(cosine, parts(saved))]))


def evaluate(support, exam, model=None):
    results = {}
    for k in support:
        sx, sy = support[k]
        qx, qy = exam[k]
        bank = score_batch(sx.reshape(-1, 512, 4), model)
        replies = score_batch(qx.reshape(-1, 512, 4), model)
        for m, scores in replies.items():
            scores_cond, direct, explain = answer(scores, qy, bank[m], sy)
            results.setdefault(m, {})[k] = (scores_cond, direct, explain)
    return results


def values(log, cond=True):
    idx = 0 if cond else 1
    main = log["mixed"][idx]
    return np.vstack([main, *[log[k][idx] for k in TASKS]])


def stats(log):
    scores = values(log)
    return dict(
        conditioned=scores.mean(1).tolist(),
        direct=values(log, False).mean(1).tolist(),
        both=float(np.prod(scores[:2], axis=0).mean()),
        coupled=scores[:2, ::2].mean(1).tolist(),
        independent_wicks=scores[:2, 1::2].mean(1).tolist(),
        support={k: v[2] for k, v in log.items()},
    )


def compare(row):
    s = {k: values(v) for k, v in row.items()}
    target = s["centered"]
    direct = values(row["centered"], False)

    def joint(a, b):
        # Both questions share an episode. Resample their paired average.
        return paired(a[:2].mean(0, keepdims=True), b[:2].mean(0, keepdims=True))

    gains = {
        k: joint(target, v)
        for k, v in {**s, "without_support": direct}.items()
        if k != "centered"
    }
    recovery = paired(target[2:], s["plain"][2:])
    learning = paired(target[2:], s["center_init"][2:])
    strong = max(s[k][2:].mean() for k in ("raw", "bands"))
    # Old full-vector failure stands. The new claim requires different answers
    # on the same bank AND preservation of the original three task families.
    gate = dict(
        new_mechanism=bool(
            gains["equivariant"]["macro"] >= 0.05
            and gains["equivariant"]["ci95"][0] > 0
            and min((target[2:] - s["equivariant"][2:]).mean(1)) >= -0.05
            and target[1, 1::2].mean() >= 0.75
        ),
        two_questions=bool(
            min(target[:2].mean(1)) >= 0.65
            and np.prod(target[:2], axis=0).mean() >= 0.5
        ),
        learned=bool(
            all(
                gains[k]["macro"] >= 0.05 and gains[k]["ci95"][0] > 0
                for k in ["plain", "center_init", "without_support"]
            )
        ),
        simple=bool(min(gains[k]["macro"] for k in ("raw", "bands")) >= -0.05),
        protect=bool(
            min(recovery["tasks"][:2]) >= -0.05
            and recovery["tasks"][2] >= 0.05
            and recovery["macro"] >= 0.02
            and recovery["ci95"][0] > 0
        ),
        same_learning=bool(
            learning["macro"] >= 0.02
            and learning["ci95"][0] > 0
            and target[2:].mean() >= max(0.35, strong - 0.05)
        ),
    )
    return dict(
        models={k: stats(v) for k, v in row.items()},
        mixed_gains=gains,
        three_vs_plain=recovery,
        three_vs_own_init=learning,
        gate=gate,
    )


@torch.no_grad()
def quote_check(model, exam):
    # Round the synthetic source first, as for quotations on a price lattice.
    x = exam["mixed"][0].reshape(-1, 512, 4)
    changed = 0
    largest = 0.0
    worst = 0.0
    for lo in range(0, len(x), 112):
        vals = x[lo : lo + 112]
        prices = np.round(restore(vals, np.full(len(vals), 1.0e5)), 4)
        inputs = torch.from_numpy(relative(prices))
        z = model(inputs)
        worst = max(
            worst, float((reflection(z) - model(reflection(inputs))).abs().max())
        )
        z2 = np.frombuffer(z.numpy().tobytes(), dtype="<f8").copy().reshape(-1, 2048)
        fields = model.inverse(torch.from_numpy(z2)).numpy()
        if not np.isfinite(fields).all():
            raise ValueError("bad inverse")
        g, b, u, d = fields.transpose(2, 0, 1) / 1.0e4
        c = (g + b).cumsum(1)
        o = c - b
        y = prices[:, :1, :1] * np.exp(
            np.stack([o, np.maximum(o, c) + u, np.minimum(o, c) - d, c], -1)
        )
        changed += int((np.rint(y * 1.0e4) != np.rint(prices * 1.0e4)).sum())
        largest = max(largest, float(abs(y - prices).max()))
    if changed or worst >= 1.0e-9:
        raise ValueError("price/geometry failure")
    return dict(
        windows=len(x),
        ohlc_fields=int(x.size),
        changed=changed,
        max_abs=largest,
        reflection_error=worst,
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    name = a.parse_args().run
    if not name.isalnum():
        raise ValueError("run ID")
    if np.__version__ != "2.3.3" or torch.__version__.split("+")[0] != "2.8.0":
        raise ValueError("dependencies")
    for f, h in json.loads((ROOT / "release.json").read_text())["files"].items():
        if digest(ROOT / f) != h:
            raise ValueError(f)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=False)
    lock = json.loads((ROOT / "configs/lineage.json").read_text())["locked"]
    # No evaluation examples during replay or fitting.
    states = {}
    receipt = {}
    for seed in (42, 43):
        torch.manual_seed(seed)
        base = Screen()
        states[seed] = {}
        receipt[seed] = {}
        for kind, arch in [
            ("plain", False),
            ("equivariant", True),
            ("centered", "centered"),
        ]:
            model = Screen(arch)
            model.load_state_dict(base.state_dict())
            state, stamp = trial(model, kind, out, seed)
            requirement = lock[str(seed)][kind if kind != "centered" else "equivariant"]
            keys = (
                ["init", "exposure"]
                if kind == "centered"
                else ["init", "exposure", "final"]
            )
            if any(stamp[k] != requirement[k] for k in keys):
                raise ValueError("control identity")
            receipt[seed][kind] = stamp
            states[seed][kind] = state
            if kind == "centered":
                states[seed]["center_init"] = model.memory.eval()
            print(seed, kind, stamp["final"], flush=True)
    support = dict(frames(351602, SUPPORT))
    exam = dict(frames(998115, TEST))
    analytic = evaluate(support, exam)
    decisions = {}
    for seed, group in states.items():
        row = analytic.copy()
        for kind, model in group.items():
            row[kind] = evaluate(support, exam, model)["model"]
        decisions[seed] = compare(row)
        decisions[seed]["quote_check"] = quote_check(group["centered"], exam)
        np.savez_compressed(
            out / f"scores-{seed}.npz",
            **{
                k + suffix: values(v, c)
                for k, v in row.items()
                for suffix, c in (("_conditioned", True), ("_direct", False))
            },
        )
        print(seed, decisions[seed]["gate"], flush=True)
    common = sum(
        all(v["three_vs_own_init"]["tasks"][i] > 0 for v in decisions.values())
        for i in range(3)
    )
    result = dict(
        release=digest(ROOT / "release.json"),
        replay=receipt,
        results=decisions,
        support=SUPPORT,
        cases=TEST,
        common_improved=common,
        order=["mixed_direction", "mixed_activity", *TASKS],
        recommend_cuda=bool(
            common >= 2 and all(all(v["gate"].values()) for v in decisions.values())
        ),
        files={p.name: digest(p) for p in sorted(out.glob("*.np*"))},
    )
    (out / "results.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
