"""One frozen readback screen. CPU-only synthetic states and a new iid panel."""

import argparse
import hashlib
import json
import subprocess
import numpy as np
import torch
from .candles import ROOT, C, inputs, batch
from .model import Codec
from .path import S, ridge, fit, apply, measure, verdict, probe, quality, turns

ORIGIN = json.loads((ROOT / "configs/origin.json").read_text())
OUT = ROOT / "runs"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(f, d):
    with f.open("x") as out:
        json.dump(d, out, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)


def version():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    rev = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    git("merge-base", "--is-ancestor", rev, "refs/remotes/origin/codex/babel-next")
    path = ROOT / "release.json"
    if path.read_bytes() != git("show", rev + ":./release.json"):
        raise ValueError("release")
    for f, h in json.loads(path.read_text())["files"].items():
        if sha(ROOT / f) != h:
            raise ValueError(f)
    return dict(commit=rev, release=sha(path))


def checksum(fields):
    digest = hashlib.sha256()
    for key, x in sorted(fields.items()):
        digest.update(key.encode())
        digest.update(str(x.shape).encode())
        digest.update(x.detach().numpy().tobytes())
    return digest.hexdigest()


def restore(name):
    ref = ORIGIN["parents"][name]
    f = ROOT / ref["file"]
    if sha(f) != ref["sha256"]:
        raise ValueError("parent")
    w = torch.load(f, map_location="cpu", weights_only=True)
    if w["origin"] != ORIGIN["release"]:
        raise ValueError("identity")
    t = w["report"]
    if name != f"{t['seed']}-{t['kind']}-{t['mode']}" or t["steps"] != 384:
        raise ValueError("budget")
    torch.manual_seed(t["seed"])
    m = Codec().eval()
    if checksum(m.state_dict()) != ref["init"]:
        raise ValueError("initial")
    m.load_state_dict(w["writer_and_heads"], strict=True)
    if checksum(m.state_dict()) != ref["final"]:
        raise ValueError("weight mismatch")
    return m, t["scales"]


def panel(m, s, seed, skip, size, random=None):
    g = torch.Generator().manual_seed(seed)
    vals = {}

    def put(key, x):
        vals.setdefault(key, []).append(x.double().numpy())

    if skip % 32 or size % 32:
        raise ValueError("batch")
    for i in range((skip + size) // 32):
        b = batch(g, i)
        if i * 32 < skip:
            continue
        for key in ("now", "old"):
            put(key, b[key])
        put("anchor", b["offset"])
        for key, tag in [("now", ""), ("old", "_prev")]:
            u = m.writer(inputs(b[key]), s["level"])
            put("z" + tag, u)
            put("p" + tag, m.price(u, s["level"]))
            if not tag and random is not None:
                put("random", random.writer(inputs(b[key]), s["level"]))
    block = {key: np.concatenate(v) for key, v in vals.items()}
    return block


def end(block):
    return block["now"][:, -1, 3] - block["now"][:, -2, 3]


def across(net, s, a, b, weight):
    def diff(x):
        return (x["z"] - x["z_prev"]).reshape(len(x["z"]), -1)

    def within(x):
        return x["z"][:, -1] - x["z"][:, -2]

    def summarize(estimate):
        return dict(
            skill=quality(estimate, end(b)), mae=float(np.abs(estimate - end(b)).mean())
        )

    y = end(a)
    u, v = diff(a), diff(b)
    anchored = y - a["anchor"]
    g = v @ ridge(u, anchored)
    tensor = torch.from_numpy(v.reshape(len(v), 512, 4)).float()
    learned = (
        net.delta(tensor.transpose(1, 2)).transpose(1, 2)[:, -1, 3].numpy() * s["delta"]
    )
    tail = np.arange(2044, 2048)
    x = within(b)
    estimates = dict(
        local_all_positions=x @ weight,
        local_last_only=x @ ridge(within(a), y),
        full_without_anchor=v @ ridge(u, y),
        full_plus_anchor=g + b["anchor"],
        tail_plus_anchor=v[:, tail] @ ridge(u[:, tail], anchored) + b["anchor"],
        trained_plus_anchor=learned + b["anchor"],
        trained_no_anchor=learned,
        anchor_only=b["anchor"],
        zero=np.zeros_like(end(b)),
    )
    return {k: summarize(pred) for k, pred in estimates.items()}


def refcheck(name, train, original, m):
    ref = ORIGIN["parents"][name]
    w = ref["local"]["saved_coef"]
    np.testing.assert_allclose(m["w"], w, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        abs(original["p"] - original["now"]).mean(), ref["old_price"], atol=2e-5
    )
    out = apply(m, original["z"], original["p"][:, :, 3])
    true = original["now"][:, :, 3]
    for key, target in [("original", "decoder"), ("local", "saved")]:
        label, pred = turns(true), turns(out[key])
        hits = ((label == pred) & (label != 0)).sum()
        if hits != ref["local"][target]["hits"]:
            raise ValueError("old panel")
    x = apply(m, train["z"], train["p"][:, :, 3])
    truth = train["now"][:, :, 3]
    for d in (0, 1):
        errors = {
            k: np.square(np.diff(v - truth, n=d, axis=1)).mean() for k, v in x.items()
        }
        if (
            errors["ordered"]
            > min(errors["original"], errors["local"], errors["scalar"]) + 1e-8
        ):
            raise ValueError("orthogonal fit check")


@torch.inference_mode()
def evaluate(name):
    version_id = version()
    dest = OUT / name
    dest.mkdir(exist_ok=False)
    net, s = restore(name)
    torch.manual_seed(int(name.split("-")[0]))
    random = Codec().eval()
    train = panel(net, s, C["price_seed"], 0, C["bank"], random)
    original = panel(net, s, C["price_seed"], C["bank"], C["price_n"])
    m = fit(train["z"], train["p"][:, :, 3], train["now"][:, :, 3])
    refcheck(name, train, original, m)
    print(name, "parent and original rows verified", flush=True)
    test = panel(net, s, S["holdout_seed"], 0, S["independent"], random)
    curves = apply(m, test["z"], test["p"][:, :, 3])
    prev = apply(m, test["z_prev"], test["p_prev"][:, :, 3])
    scores, rows = {}, {}
    for method, curve in curves.items():
        scores[method], rows[method] = measure(
            curve, prev[method], test, curves["local"]
        )
    outcome = verdict(scores, rows)
    direct = {
        k: probe(train[k], test[k], train["now"][:, :, 3], test["now"][:, :, 3])
        for k in ["now", "random", "z"]
    }
    direct["wrong"] = probe(
        train["z"],
        np.roll(test["z"], len(test["z"]) // 2, axis=0),
        train["now"][:, :, 3],
        test["now"][:, :, 3],
    )
    if abs(direct["wrong"]["first"] - 0.5) > S["wrong_floor"]:
        outcome["passed"] = False
    outcome["wrong_ok"] = abs(direct["wrong"]["first"] - 0.5) <= S["wrong_floor"]
    np.savez_compressed(
        dest / "audit.npz",
        **m,
        **{key + "_" + k: v for key, d in rows.items() for k, v in d.items()},
    )
    np.savez_compressed(dest / "paths.npz", true=test["now"][:, :, 3], **curves)
    items = {k: sha(dest / k) for k in ["audit.npz", "paths.npz"]}
    result = dict(
        version=version_id,
        identity=name,
        weights=ORIGIN["parents"][name]["sha256"],
        train=checksum(
            {k: torch.from_numpy(train[k]) for k in ["now", "old", "anchor"]}
        ),
        evaluation=checksum(
            {k: torch.from_numpy(test[k]) for k in ["now", "old", "anchor"]}
        ),
        fitted={k: v.tolist() for k, v in m.items() if k != "idx"},
        hashes=items,
        prices=scores,
        decision=outcome,
        process_probe=direct,
        latest=across(net, s, train, test, m["w"]),
    )
    save(dest / "score.json", result)
    print(name, outcome["passed"], flush=True)


def review():
    rev = version()
    records = {}
    panels = set()
    for i in ORIGIN["parents"]:
        path = OUT / i
        r = json.loads((path / "score.json").read_text())
        if (
            r["version"] != rev
            or r["identity"] != i
            or r["weights"] != ORIGIN["parents"][i]["sha256"]
        ):
            raise ValueError(i)
        panels.add((r["train"], r["evaluation"]))
        for p, h in r["hashes"].items():
            if sha(path / p) != h:
                raise ValueError(p)
        records[i] = r
    if len(panels) != 1:
        raise ValueError("different panels")
    save(
        OUT / "verdict.json",
        dict(
            primary=all(
                r["decision"]["passed"]
                for n, r in records.items()
                if n.endswith("cross")
            ),
            runs=records,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=[*ORIGIN["parents"], "review"])
    a = parser.parse_args()
    if a.name == "review":
        review()
    else:
        evaluate(a.name)
