"""One closed CPU screen. No trained network, development quote or weight crosses into simulation."""

import json
import hashlib
import subprocess
import tarfile
import sys
import numpy as np
import torch
from .search import ROOT, P, sha, read
from . import market, simulation


def verify():
    if (
        not __debug__
        or sys.version_info[:2] != (3, 13)
        or np.__version__ != "2.3.3"
        or torch.__version__.split("+")[0] != "2.8.0"
    ):
        raise RuntimeError("CPU release environment")

    def git(*cmd):
        return subprocess.check_output(["git", "-C", str(ROOT), *cmd])

    release = ROOT / "release.json"
    commit = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    assert commit and git("show", commit + ":./release.json") == release.read_bytes()
    git("merge-base", "--is-ancestor", commit, "origin/codex/babel-next")
    for k, h in read(release)["files"].items():
        assert sha(ROOT / k) == h and not (ROOT / k).is_symlink()
    base = ROOT.parents[1]
    criteria = read(ROOT / "configs/retention.json")
    for d in criteria["references"]:
        assert sha(base / d["path"]) == d["sha256"]
    archive = base / criteria["archive"]["path"]
    assert sha(archive) == criteria["archive"]["sha256"]
    parents = {}
    with tarfile.open(archive, "r:gz") as bundle:
        for name, h in criteria["parents"].items():
            f = bundle.extractfile(name)
            assert f and hashlib.file_digest(f, "sha256").hexdigest() == h
            parents[name] = h
    return dict(
        commit=commit,
        release=sha(release),
        parents=parents,
        python=sys.version,
        numpy=np.__version__,
        torch=str(torch.__version__),
    )


def decide(actual, sim):
    m = actual["development1"]
    minimum = P["real_eval_minimum"]
    checks = dict(
        products=m["products"] >= minimum["products"],
        blocks=m["blocks"] >= minimum["blocks"],
        protected=all(
            v["protected"] == v["count"] for v in actual["protected"].values()
        ),
        mask=sim["probe"]["mask_isolated"],
        gradient=all(
            min(a["writer_norms"]) > 1e-10 for t in sim["trials"] for a in t["audits"]
        ),
    )
    real = {}
    for side, s in m["sides"].items():
        rank = s["example_only"]
        eligible = rank["eligible"]
        known = {k: v["macro"] for k, v in s["known_rule"].items() if k != "raw" and v}
        available = {
            k: v["auc"]
            for k, v in rank.get("scores", {}).items()
            if k not in ("raw", "profile_raw", "activity_raw")
        }
        simple = {k: v for k, v in available.items() if not k.startswith("current")}
        data = rank.get("scores", {}).get("anchor", {})
        support = (
            min(s["counts"]) >= minimum["per_class"]
            and eligible
            and data.get("cells", 0) >= P["example_min_cells"]
            and np.count_nonzero(data.get("count", [])) >= P["example_min_blocks"]
        )
        checks["coverage" + side] = bool(support)
        checks["rank_room" + side] = bool(
            simple and max(simple.values()) < P["max_raw_baseline"]
        )
        checks["readable" + side] = bool(
            simple and max(simple.values()) >= P["min_transfer_auc"]
        )
        real[side] = dict(
            best_fixed_lookup=max(known.values(), default=None),
            best_fixed_retrieval=max(simple.values(), default=None),
            lookup_open=bool(known and max(known.values()) < P["max_raw_baseline"]),
        )
    trials = {(t["seed"], t["learn"], t["full"]): t for t in sim["trials"]}
    evidence = []
    for seed in P["seeds"]:
        for learn in (False, True):
            t = trials[seed, learn, True]

            def values(key):
                return np.array(
                    [
                        [k["joint"], k["example"]["auc"]["network"]]
                        for k in key["tasks"].values()
                    ]
                )

            v = values(t["terminal"])
            pre = v - values(t["initial"])
            extra = v - values(trials[seed, learn, False]["terminal"])
            rewrite = v - values(trials[seed, False, True]["terminal"])
            evidence.append(
                dict(
                    seed=seed,
                    learn=learn,
                    vs_init=pre.tolist(),
                    vs_close=extra.tolist(),
                    vs_fixed=rewrite.tolist(),
                    transfer=bool(
                        (v[:, 1] >= P["min_transfer_auc"]).all()
                        and min(pre.min(), extra.min()) >= -P["synthetic_tolerance"]
                    ),
                    learned_advantage=bool(
                        t["terminal"]["change"] >= P["min_code_fraction"]
                        and rewrite[:, 1].mean() >= P["learning_lower_bound"]
                        and rewrite.min() >= -P["synthetic_tolerance"]
                    ),
                    relation_gain=bool(extra[:, 1].mean() >= P["transfer_gain"]),
                )
            )
    fixed = [x for x in evidence if not x["learn"]]
    learned = [x for x in evidence if x["learn"]]
    # Positive feasibility is distinct from a learned advantage. Do not promote a writer
    # without a matched comparison. Use at most one mutually exclusive GPU question.
    feasible = all(checks.values())
    if feasible and all(x["transfer"] and x["learned_advantage"] for x in learned):
        decision = "learned_vs_fixed"
    elif feasible and all(x["transfer"] and x["relation_gain"] for x in fixed):
        decision = "full_vs_close_fixed_memory"
    elif feasible and all(x["transfer"] for x in fixed):
        decision = "query_reading_only"
    else:
        decision = "stop"
    return dict(
        checks=checks,
        real=real,
        synthetic=evidence,
        decision=decision,
        generation_only=True,
        real_weights_run=False,
        holdout=False,
    )


def save(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def main():
    identity = verify()
    out = ROOT / "runs/screen"
    out.mkdir(exist_ok=False, parents=True)
    save(out / "verified.json", identity)
    ref = ROOT.parents[1] / "experiments"
    actual = market.run(
        ref / "20261215_event_memory_v3/runs/pre_gpu/cache",
        ref / "20261216_reference_gpu_v2/runs/review_139952adcfe8",
        out,
    )
    save(out / "market.json", actual)
    print(
        "Verified prior panel, two parent packages, example replay and arithmetic",
        flush=True,
    )
    synth = simulation.run()
    save(out / "synthetic.json", synth)
    decision = decide(actual, synth)
    save(out / "decision.json", decision)
    save(
        out / "complete.json",
        dict(identity=identity, sha256={p.name: sha(p) for p in sorted(out.iterdir())}),
    )
    print(decision, flush=True)


if __name__ == "__main__":
    main()
