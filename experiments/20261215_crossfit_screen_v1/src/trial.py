"""Sealed, synthetic-only CPU entry and clean-process replay."""

import json
import hashlib
import subprocess
import argparse
from pathlib import Path
import numpy as np
import torch
from .candles import C, ROOT
from .training import train, checksum, model, scales
from .price import evaluate
from .transfer import headless


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write(f, d):
    with f.open("x") as stream:
        json.dump(d, stream, allow_nan=False, sort_keys=True, indent=2)


def release():
    seal = ROOT / "release.json"

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    commit = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    git("merge-base", "--is-ancestor", commit, "refs/remotes/origin/codex/babel-next")
    if seal.read_bytes() != git("show", commit + ":./release.json"):
        raise ValueError("unpublished")
    checks = json.loads(seal.read_text())["files"]
    for path, h in checks.items():
        if sha(ROOT / path) != h:
            raise ValueError(path)
    if {str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")} != {
        k for k in checks if k.startswith("src/")
    }:
        raise ValueError("source")
    return dict(
        commit=commit,
        seal=sha(seal),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )


def folder(seed, kind, mode):
    return ROOT / "runs" / f"{seed}-{kind}-{mode}"


@torch.inference_mode()
def measure(m, s):
    m.eval()
    rows, digest = headless(m, s)
    return rows, dict(panel=digest, metrics=evaluate(m, s))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fit", "replay"])
    p.add_argument("seed", type=int, choices=C["seeds"])
    p.add_argument("kind", choices=C["stores"])
    p.add_argument("mode", choices=C["modes"])
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    origin = release()
    dest = folder(a.seed, a.kind, a.mode)
    f = dest / "final.pt"
    if a.action == "fit":
        dest.mkdir(parents=True, exist_ok=False)
        m, opt, report, log = train(a.seed, a.kind, a.mode)
        torch.save(
            dict(
                writer_and_heads=m.state_dict(),
                opt=opt.state_dict(),
                log=log,
                report=report,
                origin=origin,
            ),
            f,
        )
        write(
            dest / "checkpoint.json",
            dict(sha256=sha(f), final=checksum(m.state_dict())),
        )
        return
    ck = json.loads((dest / "checkpoint.json").read_text())
    if sha(f) != ck["sha256"]:
        raise ValueError("checkpoint")
    state = torch.load(f, map_location="cpu", weights_only=True)
    m = model(a.seed)
    s, _ = scales()
    report = state["report"]
    if origin != state["origin"] or checksum(m.state_dict()) != report["initial"]:
        raise ValueError("origin")
    if (report["seed"], report["kind"], report["mode"]) != (a.seed, a.kind, a.mode):
        raise ValueError("identity")
    zero, reference = measure(m, s)
    m.load_state_dict(state["writer_and_heads"], strict=True)
    opt = torch.optim.AdamW(m.parameters(), foreach=False)
    opt.load_state_dict(state["opt"])
    if checksum(m.state_dict()) != ck["final"] or any(
        int(v["step"]) != C["steps"] for v in opt.state.values()
    ):
        raise ValueError("restore")
    rows, results = measure(m, s)
    if results["panel"] != reference["panel"]:
        raise ValueError("panels")
    rows.update({"init_" + k: v for k, v in zero.items()})
    filename = dest / "predictions.npz"
    with filename.open("xb") as stream:
        np.savez_compressed(stream, **rows)
    write(
        dest / "verified.json",
        dict(
            origin=origin,
            training=report,
            checkpoint=ck,
            rows=sha(filename),
            zero=reference,
            **results,
        ),
    )
    print("Replayed", Path(dest).name, flush=True)


if __name__ == "__main__":
    main()
