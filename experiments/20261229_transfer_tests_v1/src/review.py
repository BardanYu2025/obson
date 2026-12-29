"""Read verified numeric arrays only. No network or pickle loading."""

import json
import io
import hashlib
import tarfile
import numpy as np
from .identity import CFG, read, ROOT
from .checks import sha, ensure
from .geometry import BASES, NETWORKS


def stamp(data):
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def unpack(path):
    receipt = read(path.with_name(path.name + ".json"))
    ensure(
        receipt["sha256"] == sha(path) and receipt["bytes"] == path.stat().st_size,
        "review hash",
    )
    want = {
        "score-seal.json",
        "plan-receipt.json",
        "plan.json",
        "addresses.npz",
        "controls.npz",
        "result.json",
        *(arm + "/all-scores.npz" for arm in CFG["arms"]),
    }
    seen = set()
    got = {}
    with tarfile.open(path, "r|gz") as t:
        for item in t:
            ensure(item.name not in seen and item.isfile(), "duplicate/member")
            seen.add(item.name)
            if item.name in want:
                ensure(item.size < 128 * 1024**2, "member size")
                got[item.name] = t.extractfile(item).read()
    ensure(
        len(seen) == receipt["members"] and set(got) == want,
        "missing model comparisons",
    )
    return got


def verify(got, panel, ids, group, raw):
    sig = json.loads(got["score-seal.json"])
    plan = stamp(got["plan.json"])
    ensure(
        plan == json.loads(got["plan-receipt.json"]) and sig["plan"] == plan["sha256"],
        "plan",
    )
    policy = read(ROOT / "configs/binding.json")
    contract = json.loads(got["plan.json"])["contract"]
    for k in ["release", "commit"]:
        ensure(contract["device"][k] == policy[k], k)
    ensure(contract["gallery"] == read(ROOT / "configs/gallery.json"), "wrong gallery")
    ensure(stamp(got["controls.npz"]) == sig["controls"], "controls hash")
    with np.load(io.BytesIO(got["controls.npz"]), allow_pickle=False) as data:
        for k, v in [("ids", ids), ("group", group)]:
            np.testing.assert_array_equal(data[k], v)
        for k in BASES:
            np.testing.assert_allclose(data[k], raw[k], atol=1e-11, rtol=0)
        # Use the exact scores from the original GPUs' package, including near ties.
        controls = {k: data[k] for k in BASES}
    with np.load(io.BytesIO(got["addresses.npz"]), allow_pickle=False) as a:
        for prefix, key in [("gallery", "write"), ("query", "dev")]:
            for j, tag in enumerate(["product", "contract", "offset"]):
                np.testing.assert_array_equal(
                    a[prefix + "_" + tag], [x[j] for x in panel.rows[key]]
                )
    report = json.loads(got["result.json"])
    models = {}
    for arm in CFG["arms"]:
        ref = got[arm + "/all-scores.npz"]
        ensure(stamp(ref) == sig["scores"][arm], arm)
        entry = report["arms"][arm]["price_replay"]
        ensure(
            max(entry["max_abs_window_drift_bp"]) <= 0.001
            and max(entry["mean_abs_coverage_drift"]) <= 1e-5,
            "replay",
        )
        with np.load(io.BytesIO(ref), allow_pickle=False) as s:
            np.testing.assert_array_equal(s["row"], np.arange(len(ids)))
            models[arm] = {k: s["sim_" + k] for k in NETWORKS}
            for v in models[arm].values():
                ensure(
                    v.shape == ids.shape
                    and np.isfinite(v).all()
                    and abs(v).max() <= 1.000000001,
                    "cosine",
                )
    return controls, models
