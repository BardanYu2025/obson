"""A and B share a checkpoint. Standalone restore never imports the source checkout."""

import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import numpy as np
import torch
from .identity import ROOT, CFG, read, save, sha, release, check
from .train import ARMS, Trial, fingerprint
from .data import digest
from .pack import write_state, pack, unpack
from .evaluate import replay, archive
from .scope import validate_plan, validate_completed


def stamp(path):
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def inventory():
    return {
        "experiment/" + name: ROOT / name
        for name in [*read(ROOT / "release.json")["files"], "release.json"]
    }


def manifest(work):
    return {k: work / k for k in ("plan.json", "plan-receipt.json", "panels.npz")}


def bind(work, base, p):
    validate_plan(base)
    archive(work / "panels.npz", p)
    save(
        work / "plan.json",
        dict(
            **base,
            addresses=stamp(work / "panels.npz"),
            exposure={k: digest(v) for k, v in p.items()},
        ),
    )
    save(work / "plan-receipt.json", stamp(work / "plan.json"))
    return sha(work / "plan.json")


def verify(work, pilot=False):
    f = work / "plan.json"
    check(f, read(work / "plan-receipt.json"))
    plan = read(f)
    validate_plan(plan)
    if (
        plan["pilot"] != pilot
        or plan["source"]["release"] != release()
        or plan["protocol"] != CFG
    ):
        raise ValueError("wrong plan")
    check(work / "panels.npz", plan["addresses"])
    with np.load(work / "panels.npz", allow_pickle=False) as z:
        if {k: digest(z[k]) for k in z.files} != plan["exposure"]:
            raise ValueError("panel changed")
    return plan, sha(f)


def checkpoint(t, folder, token):
    latest = folder / "latest.json"
    old = read(latest) if latest.exists() else None
    f = folder / f"step-{t.i}.pt"
    write_state(f, t.state(token))
    note = dict(seed=t.seed, plan=token, step=t.i, file=f.name, **stamp(f))
    save(latest, note)
    if t.i == CFG["steps"] // 2:
        save(folder / "half.json", note)
    if old and old["step"] not in (t.i, CFG["steps"] // 2):
        previous = folder / f"step-{int(old['step'])}.pt"
        if (
            old["seed"] == t.seed
            and old["plan"] == token
            and previous.name == old["file"]
        ):
            check(previous, old)
            previous.unlink()
    return note


def resume(t, folder, token):
    note = read(folder / "latest.json")
    if (
        note["file"] != f"step-{int(note['step'])}.pt"
        or note["seed"] != t.seed
        or note["plan"] != token
    ):
        raise ValueError("foreign checkpoint")
    f = folder / note["file"]
    check(f, note)
    t.load(torch.load(f, map_location="cpu", weights_only=True), token)
    if t.i != note["step"]:
        raise ValueError("counters")
    if t.i == CFG["steps"] // 2 and not (folder / "half.json").exists():
        save(folder / "half.json", note)


def seed_files(work, seed):
    path = work / "review"
    out = [path / f"{tag}-{seed}.json" for tag in ("score", "training")]
    for stage in ("zero", ""):
        for k in ARMS:
            out.append(path / f"{seed}-{stage}{k}-readers.npz")
        for k in (*ARMS, "C"):
            for method in ("direct", "ridge"):
                out.append(path / f"{seed}-{stage}{k}_{method}.npz")
    return out


def restore_core(root, device):
    for name, note in read(root / "members.json").items():
        check(root / name, note)
    w = torch.load(root / "witness.pt", weights_only=True, map_location="cpu")
    pilot = "next" in w
    plan, token = verify(root, pilot)
    t = Trial(w["seed"], device)
    resume(t, root, token)
    if t.i != (CFG["pilot_steps"] if pilot else CFG["steps"]):
        raise ValueError("end step")
    got = replay(t, w["x"].numpy())
    for k in ARMS:
        for a, b in zip(got[k], w["out"][k], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    if pilot:
        t.advance(tuple(x.numpy() for x in w["next"]), False)
        if {k: fingerprint(net) for k, net in t.models.items()} != w["continued"]:
            raise ValueError("AdamW continuation")
    else:
        if plan["pilots"][str(t.seed)]["initial"] != t.init:
            raise ValueError("init")
        score = read(root / f"score-{t.seed}.json")
        for k in ARMS:
            if score["weights"][k] != fingerprint(t.models[k]):
                raise ValueError("score identity")
            with np.load(root / f"{t.seed}-{k}-readers.npz") as f:
                z = f["live_sample"]
                if k == "B":
                    compressed = ((z - f["pca_mean"]) @ f["pca_columns"]).astype("f4")
                    np.testing.assert_allclose(
                        compressed, f["pca_sample"], atol=1e-6, rtol=1e-6
                    )
                for tag in ["live", "pca"] if k == "B" else ["live"]:
                    y = (
                        f[tag + "_sample"] @ f[tag + "_direct_matrix"]
                        + f[tag + "_direct_offset"]
                    )
                    np.testing.assert_allclose(
                        y.reshape(-1, 512, 4), f[tag + "_decoded"], atol=1e-9
                    )
    print(
        "Clean process restored both networks, AdamW, states and original readout,",
        "verified next update" if pilot else "verified terminal scores and PCA",
        flush=True,
    )


def publish(work, t, x, following=None):
    folder = work / f"seed-{t.seed}"
    note = read(folder / "latest.json")
    if note["plan"] != sha(work / "plan.json") or note["step"] != t.i:
        raise ValueError("export identity")
    check(folder / note["file"], note)
    files = {**inventory(), **manifest(work)}
    example = dict(seed=t.seed, x=torch.tensor(x), out=replay(t, x))
    if following is not None:
        if not read(work / "plan.json")["pilot"]:
            raise ValueError("next step in formal export")
        t.advance(following, False)
        example.update(
            next=[torch.tensor(v) for v in following],
            continued={k: fingerprint(v) for k, v in t.models.items()},
        )
    else:
        half = read(folder / "half.json")
        if (
            half["step"] != CFG["steps"] // 2
            or half["plan"] != note["plan"]
            or half["seed"] != t.seed
        ):
            raise ValueError("half checkpoint")
        check(folder / half["file"], half)
        files.update({k: folder / k for k in ("half.json", half["file"])})
        files.update({f.name: f for f in seed_files(work, t.seed)})
        for file in (
            "truth.npz",
            "fixed.json",
            *[
                f"{s}{n}.npz"
                for s in ("mix", "close")
                for n in (CFG["compact"], CFG["width"])
            ],
        ):
            files[file] = work / "review" / file
    write_state(folder / "witness.pt", example)
    files.update({k: folder / k for k in ("latest.json", "witness.pt", note["file"])})
    dest = work / "download" / f"mechanism-pair-{t.seed}.tar.gz"
    receipt = pack(dest, files)
    if t.device.type == "cuda":
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp).resolve()
        unpack(dest, receipt, root)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        subprocess.run(
            [sys.executable, "-B", "-m", "src.cli", "restore", str(root)],
            cwd=root / "experiment",
            env=env,
            check=True,
        )
    save(dest.with_suffix(".gz.json"), receipt)
    return receipt


def check_receipt(work, note):
    f = work / "download" / note["name"]
    check(f, note)
    if read(f.with_suffix(".gz.json")) != note:
        raise ValueError("receipt")


def export(work, receipts, decision):
    review = work / "review"
    validate_completed(decision, read(work / "plan.json"))
    save(review / "decision.json", decision)
    save(review / "archives.json", receipts)
    files = {**manifest(work)}
    for k in [
        "decision",
        "archives",
        "fixed",
        *[
            f"{label}-{seed}"
            for seed in CFG["seeds"]
            for label in ("training", "score")
        ],
    ]:
        files[k + ".json"] = review / (k + ".json")
    for seed in CFG["seeds"]:
        key = f"seed-{seed}/latest.json"
        files[key] = work / key
        for arm in ARMS:
            # Small examples only. Full matrices, raw u/v and predictions live in the large archive.
            with np.load(review / f"{seed}-{arm}-readers.npz") as z:
                sample = review / f"examples-{seed}-{arm}.npz"
                archive(
                    sample,
                    {
                        k: z[k]
                        for k in z.files
                        if k.endswith(("_input", "_sample", "_decoded"))
                    },
                )
                files[sample.name] = sample
    dest = work / "download" / "mechanism-review.tar.gz"
    note = pack(dest, files)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        unpack(dest, note, Path(tmp))
    save(dest.with_suffix(".gz.json"), note)
    for receipt in [*receipts.values(), note]:
        check_receipt(work, receipt)
    save(
        work / "complete.json",
        dict(
            plan=sha(work / "plan.json"),
            review=note,
            archives=receipts,
            scope=decision["scope"],
            **{
                k: decision[k]
                for k in (
                    "mandate",
                    "promotion_allowed",
                    "final_opened",
                    "original_eligible",
                    "protection",
                    "conclusions",
                )
            },
        ),
    )
    print(
        "Development complete",
        decision["scope"],
        "No promotion. Opposed protection unresolved.",
        flush=True,
    )
    print("Review", dest, note["sha256"], flush=True)


def preserve(work, cmd, exc):
    dest = work / "download" / f"interrupted-{time.time_ns()}"
    dest.mkdir(parents=True)
    save(
        dest / "stop.json",
        dict(
            command=cmd,
            reason=repr(exc),
            complete=False,
            scope="mechanism_only",
            promotion_allowed=False,
        ),
    )
    files = {**inventory(), "stop.json": dest / "stop.json"}
    for k, f in manifest(work).items():
        if f.is_file():
            files[k] = f
    for seed in CFG["seeds"]:
        folder = work / f"seed-{seed}"
        if (folder / "latest.json").is_file():
            note = read(folder / "latest.json")
            f = folder / f"step-{int(note['step'])}.pt"
            check(f, note)
            for path in (f, folder / "latest.json"):
                files[folder.name + "/" + path.name] = path
    save(dest / "partial.tar.gz.json", pack(dest / "partial.tar.gz", files))
    print("Partial only, preserve work directory and logs.", dest, flush=True)
