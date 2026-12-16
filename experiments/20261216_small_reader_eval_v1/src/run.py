"""Independent local scoring from a hash-checked paired review. No weights."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import numpy as np
from .panel import ROOT, B, P, sha, read, digest, panel, prepare
from .score import score, summarize, resamples, progress


def require(test, msg):
    if not test:
        raise ValueError(msg)


def verify():
    r = ROOT / "release.json"

    def git(*cmd):
        return subprocess.check_output(["git", "-C", str(ROOT), *cmd])

    ref = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    require(ref and git("show", ref + ":./release.json") == r.read_bytes(), "release")
    git("merge-base", "--is-ancestor", ref, "origin/codex/babel-next")
    for name, h in read(r)["files"].items():
        require(sha(ROOT / name) == h, "source " + name)
    require(np.__version__ == "2.3.3", "numpy version")
    return dict(commit=ref, release=sha(r))


def extract(path, receipt):
    note = read(receipt)
    require(
        note["name"] == "readout-review.tar.gz"
        and path.stat().st_size == note["bytes"]
        and sha(path) == note["sha256"],
        "review digest",
    )
    allowed = {
        "plan.json",
        "plan-receipt.json",
        "schedule.npy",
        "decision.json",
        "archives.json",
        "calibration-1.npz",
        "development-1.npz",
    }
    for seed in P["seeds"]:
        allowed.update(
            [f"seed-{seed}/latest.json", f"train-{seed}.npz", f"score-{seed}.json"]
        )
        allowed.update(f"{seed}-{a}.npz" for a in P["arms"])
    result = {}
    left = set(note["members"]) | {"members.json"}
    with tarfile.open(path, "r|gz") as t:
        for m in t:
            require(
                m.isfile() and m.name in left and m.size <= 256 * 2**20,
                "invalid member",
            )
            left.remove(m.name)
            blob = t.extractfile(m).read()
            if m.name == "members.json":
                require(json.loads(blob) == note["members"], "receipt")
            else:
                require(
                    dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
                    == note["members"][m.name],
                    m.name,
                )
                if m.name in allowed:
                    result[m.name] = blob
    require(not left and set(result) == allowed, "incomplete paired run")
    return result, note


def arrays(blob, names):
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        return [f[name] for name in names]


def validate(files, note, panels):
    def load(k):
        return json.loads(files[k])

    plan = load("plan.json")
    parent = B["parent"]
    require(
        not plan.get("trial")
        and plan["source"]["commit"] == parent["commit"]
        and plan["source"]["release"] == parent["release_sha256"]
        and plan["protocol"] == B["protocol"]
        and plan["cache"] == B["cache"]
        and plan["exposure"] == B["schedule"],
        "not the locked parent",
    )
    token = load("plan-receipt.json")
    require(token == note["members"]["plan.json"], "plan digest")
    table = np.load(io.BytesIO(files["schedule.npy"]), allow_pickle=False)
    require(
        table.shape == (4096, 96) and digest(table) == B["schedule"]["schedule"],
        "paired exposures",
    )
    for part, local in zip(("calibration", "development"), panels, strict=True):
        fields = ["product", "block", "offset", "starts"]
        for k, v in zip(fields, arrays(files[part + "-1.npz"], fields), strict=True):
            require(np.array_equal(v, local[k]), "panel change " + k)
    decision = load("decision.json")
    require(
        decision["holdout"] is False and set(decision["seeds"]) == {"42", "43"},
        "not complete",
    )
    vectors = {}
    logs = {}
    for seed in P["seeds"]:
        s = str(seed)
        stats = load("score-" + s + ".json")
        ck = load("seed-" + s + "/latest.json")
        package = load("archives.json")[s]["members"]
        require(
            package["latest.json"] == note["members"][f"seed-{s}/latest.json"]
            and package[ck["file"]]["sha256"] == ck["sha256"]
            and ck["plan"] == token["sha256"]
            and ck["seed"] == stats["seed"] == seed
            and ck["step"] == stats["step"] == 4096
            and ck["initial"] == stats["initial"] == plan["preflight"][s]["initial"]
            and stats["alpha"] == plan["coefficients"][s]
            and len(set(ck["final"])) == 2
            and ck["exposure"] == B["schedule"]["schedule"]
            and stats["verdict"] == decision["seeds"][s],
            "seed identity " + s,
        )
        for key in [f"score-{seed}.json", f"train-{seed}.npz"]:
            require(package[key] == note["members"][key], "trace or score differs")
        trace = arrays(files[f"train-{seed}.npz"], ["trace"])[0]
        logs[s] = progress(trace)
        for arm in P["arms"]:
            name = f"{seed}-{arm}.npz"
            require(
                stats["groups"][arm]["detail"] == note["members"][name]["sha256"],
                "bank digest",
            )
            for scope in ["whole", "address"]:
                a, b = arrays(files[name], ["cal_" + scope, "dev_" + scope])
                for v, d in zip((a, b), panels, strict=True):
                    require(
                        v.dtype == np.float16
                        and v.shape == (len(d["offset"]), 256)
                        and np.isfinite(v).all()
                        and (
                            abs(np.linalg.norm(v.astype(float), axis=1) - 1) < 0.002
                        ).all(),
                        "bad vector",
                    )
                vectors[scope, seed, arm] = a, b
    return vectors, logs, decision


def evaluate(vectors, plan):
    boot = resamples()
    margins = {}
    stats = {}
    bank = {}
    for scope in ("whole", "address"):
        for seed in P["seeds"]:
            bank[scope, seed] = {}
            for arm in P["arms"]:
                pair = vectors[scope, seed, arm]
                info, curve, all_scores = score(pair, plan[scope], boot)
                name = f"{scope}_{seed}_{arm}"
                stats[name] = info
                bank[scope, seed][arm] = (info, curve)
                margins.update({name + "_" + k: z for k, z in all_scores.items()})
    return dict(scores=stats, decision=summarize(bank)), margins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("review", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT.parent / "20261215_event_memory_v3/runs/pre_gpu/cache",
    )
    args = parser.parse_args()
    identity = verify()
    files, note = extract(args.review, args.receipt)
    panels = panel(args.cache)
    plan, support = prepare(*panels)
    require(support == read(ROOT / "configs/support.json"), "wrong conditions")
    vectors, logs, old = validate(files, note, panels)
    report, preds = evaluate(vectors, plan)
    folder = ROOT / "runs" / note["sha256"]
    folder.mkdir(parents=True, exist_ok=False)
    detail = folder / "scores.npz"
    np.savez_compressed(detail, **preds)
    report.update(
        identity=identity,
        source_review=note["sha256"],
        receipt=sha(args.receipt),
        support=support,
        trace=logs,
        original_decision=old,
        raw_scores=sha(detail),
    )
    out = folder / "assessment.json"
    out.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(out, sha(out), report["decision"]["scaling_screen"])


if __name__ == "__main__":
    main()
