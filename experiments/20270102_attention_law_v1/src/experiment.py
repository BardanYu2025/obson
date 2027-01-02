"""Synthetic fit, compact deployment and fresh-process byte-exact verification."""

from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
from attention import ARMS, SEEDS, M, Attention, train, oracle, generate, partners
from base import ROOT, ensure, read, save, sha
from codec import encode, decode, compose, serialize, load

WORLDS = ("mirror", "hidden")
DEV = 2048
PROBE = 512


def release():
    rel = ROOT / "release.json"
    for k, h in read(rel)["files"].items():
        ensure(sha(ROOT / k) == h, k)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return sha(rel)


def training(folder):
    rel = release()
    folder.mkdir(parents=True, exist_ok=False)
    summary = {}
    for world in WORLDS:
        for seed in SEEDS:
            models, audit = train(seed, world)
            key = f"{world}-{seed}"
            record = dict(release=rel, audit=audit, arms={})
            for arm, net in models.items():
                record["arms"][arm] = dict(
                    weights={
                        k: v.detach().numpy().astype("<f4").tobytes().hex()
                        for k, v in net.named_parameters()
                    },
                    integer=serialize(net.compact()).hex(),
                )
            dst = folder / (key + ".json")
            save(dst, record)
            summary[key] = sha(dst)
    save(folder / "manifest.json", dict(release=rel, files=summary))


def reload(folder, key, manifest):
    dst = folder / (key + ".json")
    ensure(sha(dst) == manifest["files"][key], "export")
    v = read(dst)
    ensure(v["release"] == manifest["release"], "id")
    out = {}
    for k in ARMS:
        net = Attention(k)
        for name, p in net.named_parameters():
            w = np.frombuffer(
                bytes.fromhex(v["arms"][k]["weights"][name]), "<f4"
            ).copy()
            with torch.no_grad():
                p.copy_(torch.from_numpy(w).reshape(p.shape))
        out[k] = bytes.fromhex(v["arms"][k]["integer"])
        ensure(serialize(net.compact()) == out[k], "kernel drift")
    return out, v["audit"]


def cases(world):
    rng = np.random.default_rng(5035)
    size = DEV if world in WORLDS else PROBE
    x = generate(rng, size, 512, world)
    anchor = rng.integers(25000, 55000, size)
    tick = rng.choice([1, 2, 4, 9], size=size)
    extra = np.zeros_like(x)
    extra[np.arange(size), rng.integers(0, 512, size)] = 2 * rng.integers(7, 33, size)
    return compose(x, anchor, tick, extra), anchor, tick


def distribution(v):
    return dict(
        mean=float(v.mean()),
        std=float(v.std()),
        p05=float(np.quantile(v, 0.05)),
        p95=float(np.quantile(v, 0.95)),
    )


def probe(data, world):
    # All ordered contexts. Four positive observations in one context.
    w = load(data).astype(float) / M
    score = (1 + 4 * w[:, :, 0]) / (2 + 4 * w.sum(-1))
    idx = np.arange(16)
    j = partners(world)
    other = np.ones((16, 16), bool)
    other[idx, idx] = False
    other[idx, j] = False
    effect = score[idx, j]
    return dict(
        consistent=int(np.sum(score[idx, idx] > 0.75)),
        flip=int(np.sum(effect < 0.25)),
        unchanged=int(np.sum(np.abs(score[other] - 0.5) < 0.05)),
        largest_false=float(np.max(np.abs(score[other] - 0.5))),
        mirror_prob=distribution(effect),
        identified=int(np.sum((w[:, :, 1] - w[:, :, 0]).argmax(1) == j)),
    )


def report(data, inputs):
    bars, a, t = inputs
    r, bits, raw = encode(bars, a, t, data)
    # Scramble rows and use only one byte string per example. No warm state.
    out = decode(r[::-1], data)[::-1]
    ensure(np.array_equal(bars, out), "OHLC")
    sizes = np.array([len(q) for q in r])
    safe = 8 * np.minimum(raw, sizes) + 1
    ensure(np.all(safe <= 8 * raw + 1), "escape")
    return dict(
        total=int(sizes.sum()),
        length=distribution(sizes),
        body=distribution(bits),
        raw=int(raw.sum()),
        guarded_bits=int(safe.sum()),
        raw_choices=int(np.sum(raw < sizes)),
        digest=hashlib.sha256(b"".join(r)).hexdigest(),
    ), (bits, sizes, safe)


def contrast(v, w):
    b, n, s = v
    h, m, q = w
    signal = h - b
    # Bootstrap entire independent records, not individual observations.
    rng = np.random.default_rng(528)
    sam = rng.integers(0, len(signal), (1024, len(signal)), dtype=np.int32)
    lo, hi = np.quantile(signal[sam].mean(1), [0.025, 0.975])
    return dict(
        gain=distribution(signal),
        range=[float(lo), float(hi)],
        fraction=float((b < h).mean()),
        stream_saving=int((m - n).sum()),
        guarded_bit_saving=int((q - s).sum()),
    )


def evaluate(folder, out):
    rel = release()
    manifest = read(folder / "manifest.json")
    ensure(manifest["release"] == rel, "unsealed")
    result = dict(
        release=rel, manifest=sha(folder / "manifest.json"), cases={}, trials={}
    )
    for world in WORLDS:
        inputs = cases(world)
        oracle_books = {
            "own": serialize(oracle("independent")),
            "given": serialize(oracle(world)),
        }
        if world == "hidden":
            oracle_books["mirror_rule"] = serialize(oracle("mirror"))
        checks = {}
        base = {}
        for k, b in oracle_books.items():
            checks[k], base[k] = report(b, inputs)
        result["cases"][world] = checks
        for seed in SEEDS:
            name = f"{world}-{seed}"
            tables, audit = reload(folder, name, manifest)
            reports = {}
            losses = base.copy()
            for k, data in tables.items():
                reports[k], losses[k] = report(data, inputs)
            prs = probe(tables["signed"], world)
            pairs = {
                k: contrast(losses["signed"], v)
                for k, v in losses.items()
                if k != "signed"
            }
            tests = {}
            for k in ("independent", "null"):
                other = cases(k)
                alt, v = report(tables["signed"], other)
                ctl, w = report(oracle_books["own"], other)
                tests[k] = dict(signed=alt, own=ctl, comparison=contrast(v, w))
            # Every trainable candidate emits exactly one 1024-byte table. Charge
            # the entire proposed table even against the uncharged count rule.
            s = reports["signed"]
            net = checks["own"]["total"] - s["total"] - len(tables["signed"])
            passed = dict(
                association=prs["flip"] == 16
                and prs["consistent"] == 16
                and prs["unchanged"] >= 220,
                better_than_controls=all(
                    pairs[k]["range"][0] > 0 and pairs[k]["stream_saving"] > 0
                    for k in ("positive", "linear", "own")
                ),
                cost_after_table=net > 0
                and s["raw"] > s["total"] + len(tables["signed"]),
                oracle_gap=abs(pairs["given"]["gain"]["mean"]) < 2.0,
            )
            result["trials"][name] = dict(
                audit=audit,
                reports=reports,
                pairs=pairs,
                probe=prs,
                stress=tests,
                net_over_own=net,
                checks=passed,
                passed=all(passed.values()),
            )
            print(name, passed, flush=True)
    result["supported"] = all(d["passed"] for d in result["trials"].values())
    save(out, result)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        training(Path(sys.argv[2]))
    elif sys.argv[1] == "evaluate":
        evaluate(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("fit | evaluate")
