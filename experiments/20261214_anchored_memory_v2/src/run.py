"""Only frozen local synthetic checkpoints and synthetic paths."""

import sys
import pathlib
import os
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import subprocess
import argparse
import tarfile
import tempfile
import torch
import numpy as np

from .data import generate, window
from .metrics import score, turns, count, events, outer, rolling, compare, judge
from .model import Memory, Arithmetic
from .layout import Anchored, origins, legacy_local


ROOT = pathlib.Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    tmp = p.with_suffix(".writing")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
    tmp.replace(p)


def sealed():
    seal = read(ROOT / "release.json")
    if seal["id"] != "20261214_anchored_memory_v2":
        raise ValueError("Wrong release")
    for rel, h in seal["files"].items():
        if sha(ROOT / rel) != h:
            raise ValueError(rel)
    files = {
        p.relative_to(ROOT).as_posix()
        for folder in ["src", "tests", "configs"]
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if files - set(seal["files"]):
        raise ValueError("Unlisted release content")
    if torch.__version__.split("+")[0] != "2.8.0" or np.__version__ != "2.3.3":
        raise ValueError("Dependency mismatch")
    return sha(ROOT / "release.json")


def git_id():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode().strip()

    rev = git("log", "-1", "--format=%H", "--", "release.json")
    if not rev:
        raise RuntimeError("Missing release commit")
    git("merge-base", "--is-ancestor", rev, "refs/remotes/origin/codex/babel-next")
    if (
        git("show", rev + ":experiments/" + ROOT.name + "/release.json")
        != (ROOT / "release.json").read_text().strip()
    ):
        raise RuntimeError("Release differs from committed version")
    return rev


def tensor_digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def fingerprint(net):
    return tensor_digest(*net.state_dict().values())


def ridge(z, y, lam):
    x = z.double()
    x0 = x.mean(0)
    y0 = y.double().mean(0)
    a = x - x0
    k = a.T @ a
    scale = k.diag().mean()
    w = torch.linalg.solve(
        k + lam * scale * torch.eye(k.size(0), dtype=k.dtype), a.T @ (y.double() - y0)
    )
    return (w, y0 - x0 @ w)


def load_parent(path, name, meta, cfg):
    if sha(path) != meta["weights"]:
        raise ValueError("incorrect parent file")
    parent = torch.load(path, map_location="cpu", weights_only=True)
    if parent["name"] != name or parent["steps"] != cfg["steps"]:
        raise ValueError("parent identity")
    net = Memory(name.split("-")[1], cfg["width"])
    net.load_state_dict(parent["model"], strict=True)
    if fingerprint(net) != meta["final"]:
        raise ValueError("parameter hash mismatch")
    return net.eval().requires_grad_(False), parent["readers"]


def apply(head, x):
    return x.double() @ head[0] + head[1]


def old_check(net, readers, meta, cfg):
    # Exact old predictions and scores remain the bridge to the previous panel.
    seed, n = cfg["previous"]
    paths = generate(seed, 0, n, "variable")
    x = window(paths)
    for policy, ref in meta["replay"].items():
        ada = policy == "adaptive"
        z = torch.cat([net.encode(t, ada) for t in x.split(128)])
        y = torch.cat([net.decode(t, ada) for t in z.split(128)])
        if (
            tensor_digest(z) != ref["state_digest"]
            or tensor_digest(y, apply(readers[policy], z)) != ref["result_digest"]
        ):
            raise ValueError("legacy prediction replay")
        if score(y, x)[0]["f1"] != ref["f1"]:
            raise ValueError("legacy metric replay")


def stored(codec, x, phase, legacy):
    if legacy:
        z = codec.net.encode(x, codec.adaptive)
    else:
        z = codec.encode(x, phase)
    if z.size() != (len(x), 192) or z.dtype != torch.float32:
        raise ValueError("width or type")
    return z.clone().contiguous()


def packed_rows(codec, z, legacy):
    # Probe coordinates use only the serialized content and prior model parameters.
    if legacy:
        return legacy_local(codec.net, z, codec.adaptive), None, None
    return codec.local(z)


def calibrate(codec, paths, phase, cfg):
    x = window(paths)
    heads = {}
    for leg, key in [(False, "anchor"), (True, "legacy")]:
        z = torch.cat(
            [
                stored(codec, t, p, leg)
                for t, p in zip(x.split(128), phase.split(128), strict=True)
            ]
        )
        feats, pos, _ = packed_rows(codec, z, leg)
        # Equal number of complete octets, exclude the padded first group on the legacy side.
        if leg:
            labels = x[:, 7:]
            feats = feats[:, 1:]
        else:
            labels = x.gather(1, pos)
        heads[key] = dict(
            raw=ridge(z, x, cfg["ridge"]),
            addressed=ridge(feats.reshape(-1, 6), labels.reshape(-1, 8), cfg["ridge"]),
        )
    return heads


def infer(codec, x, phase, leg):
    z = stored(codec, x, phase, leg)
    y = codec.net.decode(z, codec.adaptive) if leg else codec.decode(z)
    return z, y


def diagnose(codec, heads, base, phase, cfg, leg):
    x = window(base)
    z, y = infer(codec, x, phase, leg)
    h, pos, small = packed_rows(codec, z, leg)
    linear = apply(heads["raw"], z)
    segments = apply(heads["addressed"], h).flatten(1)
    if leg:
        addr = segments[:, 1:]
        complete = x[:, 7:]
        pred_complete = segments[:, 8:]
    else:
        addr = small.double().scatter(1, pos, segments)
        complete = x.gather(1, pos)
        pred_complete = segments
    s, groups = score(y, x)

    def probe(pred):
        ms, _ = score(pred, x)
        return {k: ms[k] for k in ("f1", "mae", "order", "duration", "by_lag")}

    s.update(
        outer=outer(turns(y.double()), turns(x.double())),
        raw=probe(linear),
        addressed=probe(addr),
        core_probe=events(count(turns(pred_complete), turns(complete.double()))),
        state_sha=tensor_digest(z),
        prediction_sha=tensor_digest(y, linear, addr),
    )
    if not leg:
        # Diagnostic: the same price history, a different numbering origin on re-ingestion.
        base_turns = turns(y.double())
        s["origin_change"] = {}
        for offset in (1, 8, 504):
            z1, y1 = infer(codec, x, phase + offset, False)
            if offset == 504 and not (torch.equal(z, z1) and torch.equal(y, y1)):
                raise ArithmeticError("broken phase period")
            s["origin_change"][str(offset)] = float(
                (turns(y1.double()) != base_turns).double().mean()
            )
    return s, groups, y


def assess_motion(codec, base, phase, cfg, first, legacy):
    mode = ["anchor", "drift", "legacy"]
    history = {k: [] for k in mode}
    last = {}
    truth = []
    example = {}
    for i in [*range(cfg["offsets"] + 1), cfg["far"]]:
        x = window(base, i)
        true = turns(x.double())
        if i <= cfg["offsets"]:
            truth.append(true)
        if i and not torch.equal(true[:, :-i], truth[0][:, i:]):
            raise ValueError("target changed")
        example[str(i)] = {"truth": true[0, 192 - i : 254 - i].int().tolist()}
        for key in mode:
            leg = key == "legacy"
            if i == 0:
                y = legacy if leg else first
            else:
                _, y = infer(codec, x, phase + i if key == "anchor" else phase, leg)
            pred = turns(y.double())
            example[str(i)][key] = pred[0, 192 - i : 254 - i].int().tolist()
            if i == cfg["far"]:
                last[key] = pred
            else:
                history[key].append(pred)
    return {k: rolling(history[k], torch.stack(truth), last[k]) for k in mode}, example


@torch.no_grad()
def evaluate(codec, heads, cfg):
    out = {}
    for panel, stream in cfg["streams"].items():
        base = generate(stream, 0, cfg["n"], panel, length=576)
        phase = origins(stream, cfg["n"])
        a, g, y = diagnose(codec, heads["anchor"], base, phase, cfg, False)
        b, h, t = diagnose(codec, heads["legacy"], base, phase, cfg, True)
        n = cfg["slide"]
        slide, example = assess_motion(codec, base[:n], phase[:n], cfg, y[:n], t[:n])
        out[panel] = dict(
            anchor=a,
            legacy=b,
            paired=compare(g, h, cfg),
            clusters=torch.stack([g, h]).tolist(),
            slide=slide,
            example=example,
            exposure=tensor_digest(base, phase),
            origin0=int(phase[0]),
        )
    return out


def worker(path, source, name, meta, cfg, restore):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    net, readers = load_parent(source / (name + ".pt"), name, meta, cfg)
    old_check(net, readers, meta, cfg)
    weight = path / (name + ".probes.pt")
    record = path / (name + ".json")
    if restore:
        ref = read(record)
        if sha(weight) != ref["readers"]:
            raise ValueError("wrong probe file")
        probes = torch.load(weight, map_location="cpu", weights_only=True)
    else:
        seed, n = cfg["calibration"]
        paths = generate(seed, 0, n, "mix")
        phase = origins(seed, n)
        probes = {
            key: calibrate(Anchored(net, key == "adaptive"), paths, phase, cfg)
            for key in ("fixed", "adaptive")
        }
        torch.save(probes, weight)
    result = dict(name=name, weights=meta["weights"], readers=sha(weight), methods={})
    for policy, heads in probes.items():
        result["methods"][policy] = evaluate(
            Anchored(net, policy == "adaptive"), heads, cfg
        )
    if fingerprint(net) != meta["final"] or any(
        p.grad is not None for p in net.parameters()
    ):
        raise ValueError("encoder changed")
    if restore:
        if result != ref:
            raise ValueError("probe or reconstruction mismatched")
    else:
        save(record, result)
    print("restored" if restore else "evaluated", name, flush=True)
    return result


def compact(v):
    row = {k: x for k, x in v.items() if k not in ("example", "clusters", "slide")}
    row["slide"] = {
        k: {f: value for f, value in result.items() if not f.startswith("per_parent")}
        for k, result in v["slide"].items()
    }
    return row


def matrix(path, source, cfg, parents, restore):
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        jobs = {
            name: pool.submit(worker, path, source, name, meta, cfg, restore)
            for name, meta in parents.items()
        }
        results = {name: job.result() for name, job in jobs.items()}
    panels = {}
    for panel, stream in cfg["streams"].items():
        rows = {
            name + "_" + k: v[panel]
            for name, item in results.items()
            for k, v in item["methods"].items()
        }
        if len({r["exposure"] for r in rows.values()}) != 1:
            raise ValueError("exposure mismatch")
        ctrl = Arithmetic("low")
        data = window(generate(stream, 0, cfg["n"], panel, length=576))
        baseline = score(ctrl.decode(ctrl.encode(data)), data)[0]
        panels[panel] = dict(
            rows={k: compact(v) for k, v in rows.items()},
            low=baseline,
            decision=judge(rows, cfg),
        )
    return dict(
        panels=panels, digests={name: sha(path / (name + ".json")) for name in results}
    )


def package(path, source, parents):
    dest = path / "anchored.tar.gz"
    with tarfile.open(dest, "x:gz", compresslevel=1) as tar:
        for rel in [*read(ROOT / "release.json")["files"], "release.json"]:
            tar.add(ROOT / rel, arcname=rel)
        for name in parents:
            tar.add(source / (name + ".pt"), arcname="parents/" + name + ".pt")
        for f in sorted(path.iterdir()):
            if f.suffix in (".pt", ".json"):
                tar.add(f, arcname="runs/recovered/" + f.name)
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(tmp, filter="data")
        env = dict(os.environ, PYTHONPATH=tmp, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [sys.executable, "-m", "src.run", "--restore"],
            env=env,
            check=True,
            cwd=ROOT.parents[1],
        )
        ok = read(pathlib.Path(tmp) / "runs/recovered/restored.json")
        if ok["sources"] != len(parents):
            raise RuntimeError("partial restore")
    return dict(name=dest.name, bytes=dest.stat().st_size, sha256=sha(dest), restore=ok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--id", default="primary")
    parser.add_argument("--parents", type=pathlib.Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    release = sealed()
    cfg = read(ROOT / "configs/design.json")
    parents = read(ROOT / "configs/parents.json")
    streams = [*cfg["streams"].values(), cfg["calibration"][0], cfg["previous"][0]]
    if len(set(streams)) != len(streams) or cfg["far"] != 64:
        raise ValueError("configuration changed")
    if args.restore:
        path = ROOT / "runs/recovered"
        ref = read(path / "summary.json")
        if (
            ref["release"] != release
            or matrix(path, ROOT / "parents", cfg, parents, True) != ref["matrix"]
        ):
            raise ValueError("restore mismatch")
        save(
            path / "restored.json",
            dict(sources=len(parents), exact_scores=True, release=release),
        )
        return
    if args.parents is None or not args.id.isidentifier():
        raise ValueError("missing source or invalid run")
    rev = git_id()
    source = args.parents.resolve(strict=True)
    if any(sha(source / (k + ".pt")) != v["weights"] for k, v in parents.items()):
        raise ValueError("invalid synthetic weights")
    path = ROOT / "runs" / args.id
    path.mkdir(parents=True, exist_ok=False)
    print("Four frozen synthetic checkpoints verified", flush=True)
    result = dict(
        commit=rev,
        release=release,
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        matrix=matrix(path, source, cfg, parents, False),
    )
    save(path / "summary.json", result)
    receipt = package(path, source, parents)
    save(path / "receipt.json", receipt)
    print("Verified", receipt, flush=True)


if __name__ == "__main__":
    main()
