"""Only local synthetic paths and newly initialized small models."""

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
from .metrics import score, stability, judge
from .model import Memory, Arithmetic, objective, pick, choose, cells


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
    if seal["id"] != "20261214_residual_allocation_v1":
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


def train(seed, mode, cfg):
    torch.manual_seed(seed)
    net = Memory(mode, cfg["width"])
    initial = fingerprint(net)
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr"], weight_decay=0.01, foreach=False
    )
    data = hashlib.sha256()
    trace = []
    audit = []
    for i in range(1, cfg["steps"] + 1):
        x = window(generate(cfg["stream"], i, cfg["batch"], "mix"))
        data.update(x.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        parts = objective(net, x)
        assert set(parts) == set(cfg["loss_weights"])
        loss = sum(t * cfg["loss_weights"][k] for k, t in parts.items())
        loss.backward()
        if not torch.isfinite(loss):
            raise ArithmeticError("invalid loss")
        if i == 1 or i % 128 == 0:
            norms = {
                name: torch.cat([a.grad.flatten() for a in module.parameters()])
                .norm()
                .item()
                for name, module in (
                    ("gate", net.gate),
                    ("encoder", net.encoder),
                    ("decoder", net.decoder),
                )
            }
            if min(norms.values()) <= 0:
                raise ArithmeticError("inactive module")
            audit.append(
                dict(step=i, grad=norms, terms={k: t.item() for k, t in parts.items()})
            )
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), cfg["clip"], foreach=False, error_if_nonfinite=True
        )
        opt.step()
        trace.append(loss.item())
        if i % 512 == 0:
            print(seed, mode, i, flush=True)
    return (
        net,
        opt,
        dict(
            initial=initial,
            final=fingerprint(net),
            exposure=data.hexdigest(),
            trace=trace,
            audit=audit,
        ),
    )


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


def encode(net, x, policy):
    if policy == "math":
        return net.encode(x)
    return net.encode(x, policy == "adaptive")


def decode(net, z, policy):
    if policy == "math":
        return net.decode(z)
    return net.decode(z, policy == "adaptive")


@torch.no_grad()
def calibrate(net, cfg, policies):
    seed, n = cfg["calibration"]
    x = window(generate(seed, 0, n, "mix"))
    out = {}
    for policy in policies:
        z = torch.cat([encode(net, t, policy) for t in x.split(128)])
        out[policy] = ridge(z, x, cfg["ridge"])
    return out


@torch.no_grad()
def read_cells(net, x, policy):
    states = []
    pred = []
    for t in x.split(128):
        z = encode(net, t, policy).clone().contiguous()
        if z.shape != (len(t), 192) or z.dtype != torch.float32:
            raise ValueError("state budget")
        y = decode(net, z, policy)
        if policy != "math":
            trials, priority = net.variants(t)
            ref = (
                pick(trials, choose(priority))
                if policy == "adaptive"
                else trials[:, :, 1].reshape(len(t), 512)[:, 1:]
            )
            if not torch.allclose(y, ref, atol=1e-5, rtol=1e-5):
                raise ArithmeticError("packed or full prediction differs")
        states.append(z)
        pred.append(y)
    return torch.cat(states), torch.cat(pred)


@torch.no_grad()
def evaluate(net, cfg, heads):
    out = {}
    for panel, seed in [*cfg["panels"].items(), ("bridge", cfg["previous"])]:
        if panel == "bridge":
            rng = np.random.default_rng(seed)
            base = torch.from_numpy(rng.normal(size=(cfg["n"], 512)).cumsum(1)).float()
        else:
            base = generate(seed, 0, cfg["n"], panel)
        x = window(base)
        out[panel] = dict(exposure=tensor_digest(x), target=x[0].tolist(), methods={})
        for policy, (w, b) in heads.items():
            z, y = read_cells(net, x, policy)
            stats, clusters = score(y, x)
            probe = z.double() @ w + b
            linear = score(probe, x)[0]
            if panel != "bridge":
                shifted = [y[: cfg["slide"]]]
                for t in range(1, cfg["offsets"] + 1):
                    part = window(base[: cfg["slide"]], t)
                    shifted.append(read_cells(net, part, policy)[1])
                stats["flip"] = stability(shifted)
            if policy == "adaptive":
                index = net.addresses(z[:, :128].reshape(-1, 64, 2), True)
                counts = torch.zeros(len(z), 64).scatter_add_(
                    1, index // 2, torch.ones_like(index, dtype=torch.float)
                )
                power = cells(x).square().mean(-1)
                region = power.argsort(1)
                stats["allocation"] = dict(
                    counts=[int((counts == i).sum()) for i in range(3)],
                    high=(counts.gather(1, region[:, -16:]) + 2).mean().item(),
                    low=(counts.gather(1, region[:, :16]) + 2).mean().item(),
                    sample=(counts[0] + 2).tolist(),
                )
            stats.update(
                linear=linear,
                clusters=clusters.tolist(),
                state_digest=tensor_digest(z),
                result_digest=tensor_digest(y, probe),
                sample=y[0].tolist(),
            )
            out[panel]["methods"][policy] = stats
    return out


def worker(path, name, cfg, restore):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    path = pathlib.Path(path)
    weight = path / (name + ".pt")
    record = path / (name + ".json")
    if name in ["low", "cell"]:
        net = Arithmetic(name)
        policies = ["math"]
    else:
        seed, mode = name.split("-")
        seed = int(seed)
        policies = ["fixed", "adaptive"]
    if restore:
        result = read(record)
        if sha(weight) != result["weights"]:
            raise ValueError("weight checksum")
        ck = torch.load(weight, weights_only=True, map_location="cpu")
        if ck["name"] != name:
            raise ValueError("wrong state")
        if policies != ["math"]:
            net = Memory(mode, cfg["width"])
            net.load_state_dict(ck["model"], strict=True)
            opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], foreach=False)
            opt.load_state_dict(ck["optimizer"])
            if (
                fingerprint(net) != result["run"]["final"]
                or ck["steps"] != cfg["steps"]
            ):
                raise ValueError("restored model mismatch")
            net.eval().requires_grad_(False)
        if evaluate(net, cfg, ck["readers"]) != result["panels"]:
            raise ValueError("restore mismatch")
        print("restored", name, flush=True)
    else:
        ck = {"name": name}
        run = {}
        if policies != ["math"]:
            net, opt, run = train(seed, mode, cfg)
            net.eval().requires_grad_(False)
            ck.update(
                model=net.state_dict(), optimizer=opt.state_dict(), steps=cfg["steps"]
            )
        ck["readers"] = calibrate(net, cfg, policies)
        torch.save(ck, weight)
        result = dict(
            name=name,
            weights=sha(weight),
            run=run,
            panels=evaluate(net, cfg, ck["readers"]),
        )
        save(record, result)
        print("evaluated", name, flush=True)
    return result


def matrix(path, cfg, restore):
    names = [f"{s}-{mode}" for s in cfg["seeds"] for mode in cfg["arms"]] + [
        "low",
        "cell",
    ]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        jobs = {k: pool.submit(worker, path, k, cfg, restore) for k in names}
        results = {k: j.result() for k, j in jobs.items()}
    training = {k: v["run"] for k, v in results.items() if v["run"]}
    if len({v["exposure"] for v in training.values()}) != 1:
        raise ValueError("unpaired data")
    for seed in cfg["seeds"]:
        if len({training[f"{seed}-{m}"]["initial"] for m in cfg["arms"]}) != 1:
            raise ValueError("initialization mismatch")
    out = {}
    for panel in [*cfg["panels"], "bridge"]:
        rows = {}
        groups = {}
        if len({v["panels"][panel]["exposure"] for v in results.values()}) != 1:
            raise ValueError("assessment exposure")
        for k, v in results.items():
            for t, m in v["panels"][panel]["methods"].items():
                a = k if t == "math" else k + "_" + t
                rows[a] = {
                    f: x for f, x in m.items() if f not in ("clusters", "sample")
                }
                groups[a] = m["clusters"]
        out[panel] = dict(rows=rows)
        if panel != "bridge":
            out[panel]["verdict"] = judge(rows, groups, cfg)
    return dict(
        panels=out, digests={name: sha(path / (name + ".json")) for name in names}
    )


def package(path):
    dest = path / "residual.tar.gz"
    with tarfile.open(dest, "x:gz", compresslevel=1) as tar:
        for rel in [*read(ROOT / "release.json")["files"], "release.json"]:
            tar.add(ROOT / rel, arcname=rel)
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
        if ok["sources"] != 6:
            raise RuntimeError("partial restore")
    return dict(name=dest.name, bytes=dest.stat().st_size, sha256=sha(dest), restore=ok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--id", default="primary")
    args = parser.parse_args()
    rel = sealed()
    cfg = read(ROOT / "configs/design.json")
    streams = [
        *cfg["panels"].values(),
        cfg["stream"],
        cfg["calibration"][0],
        cfg["previous"],
    ]
    if len(set(streams)) != len(streams):
        raise ValueError("streams")
    if args.restore:
        path = ROOT / "runs/recovered"
        ref = read(path / "summary.json")
        if ref["release"] != rel or matrix(path, cfg, True) != ref["matrix"]:
            raise ValueError("restore mismatch")
        save(path / "restored.json", dict(sources=6, exact_scores=True, release=rel))
        return
    if not args.id.isidentifier():
        raise ValueError("unsafe id")
    rev = git_id()
    path = ROOT / "runs" / args.id
    path.mkdir(parents=True, exist_ok=False)
    result = dict(
        commit=rev,
        release=rel,
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        matrix=matrix(path, cfg, False),
    )
    save(path / "summary.json", result)
    receipt = package(path)
    save(path / "receipt.json", receipt)
    print("Verified", receipt, flush=True)


if __name__ == "__main__":
    main()
