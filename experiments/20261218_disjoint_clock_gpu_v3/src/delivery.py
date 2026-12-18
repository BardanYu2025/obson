"""All four arms share a checkpoint. Standalone restore never imports the source checkout."""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .data import digest
from .evaluate import archive, replay
from .identity import CFG, ROOT, check, read, release, save, sha
from .pack import pack, unpack, write_state
from .readout import coefficients, direct, structure
from .scope import validate_completed, validate_plan
from .train import ARMS, Trial, fingerprint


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
    if plan["exposure"] != plan["new_support"]["exposure"]:
        raise ValueError("unsealed panel")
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
    if t.i in CFG["retained_steps"]:
        save(folder / f"retain-{t.i}.json", note)
    if old and old["step"] not in (t.i, *CFG["retained_steps"]):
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
    if t.i == CFG["steps"] // 2:
        save(folder / "half.json", note)
    if t.i in CFG["retained_steps"] and not (folder / f"retain-{t.i}.json").exists():
        save(folder / f"retain-{t.i}.json", note)
    if t.i > CFG["steps"] // 2 and not (folder / "half.json").exists():
        raise ValueError("missing half receipt")


def seed_files(work, seed):
    path = work / "review"
    out = [path / f"{tag}-{seed}.json" for tag in ("score", "training", "curve")]
    for k in ("zero", *ARMS):
        out.extend(path / f"{seed}-{k}-{suffix}.npz" for suffix in ("raw", "readers"))
    return out


def restore_core(root, device):
    w = torch.load(root / "witness.pt", map_location="cpu", weights_only=True)
    pilot = "next" in w
    plan, token = verify(root, pilot=pilot)
    t = Trial(w["seed"], device)
    resume(t, root, token)
    if t.i != (CFG["pilot_steps"] if pilot else CFG["steps"]):
        raise ValueError("unexpected restore step")
    got = replay(t, w["x"].numpy())
    for key in ARMS:
        for a, b in zip(got[key], w["out"][key], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    if pilot:
        t.advance(tuple(x.numpy() for x in w["next"]))
        if {k: fingerprint(m) for k, m in t.models.items()} != w["continued"]:
            raise ValueError("cold next update")
    else:
        if (
            t.stream != plan["pilots"][str(t.seed)]["complete_stream"]
            or plan["pilots"][str(t.seed)]["initial"] != t.init
        ):
            raise ValueError("initial mismatch")
        from .curves import verify_points

        verify_points(t)
        curve = read(root / f"curve-{t.seed}.json")
        if [r["step"] for r in curve["points"]] != CFG["marks"]:
            raise ValueError("restored curve timeline")
        for point in curve["points"]:
            for arm in ARMS:
                if (
                    fingerprint(t.replay_point(point["step"], arm))
                    != point["arms"][arm]["sha"]
                ):
                    raise ValueError("restored snapshot disagrees with curve")
        weights = read(root / f"score-{t.seed}.json")["weights"]
        for k, m in t.models.items():
            if fingerprint(m) != weights[k]:
                raise ValueError("scored weights")
            with np.load(
                root / f"{t.seed}-{k}-readers.npz", allow_pickle=False
            ) as data:
                q, a, b = coefficients(m)
                for name, array in [("q", q), ("local", a), ("bias", b)]:
                    np.testing.assert_array_equal(data[name], array)
                y = direct(data["sample"], structure(data["sample"], q), a, b)
                np.testing.assert_allclose(y, data["decoded"], rtol=1e-10, atol=1e-10)
    print(
        "Clean process restored four models, optimizer counters, stored states and",
        "the next update" if pilot else "the scored weights and price readout",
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
        t.advance(following)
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
        for step in CFG["retained_steps"]:
            key = f"retain-{step}.json"
            saved = read(folder / key)
            filename = f"step-{step}.pt"
            if (saved["step"], saved["file"], saved["plan"], saved["seed"]) != (
                step,
                filename,
                note["plan"],
                t.seed,
            ):
                raise ValueError("checkpoint milestone")
            check(folder / filename, saved)
            files.update({key: folder / key, filename: folder / filename})
        files.update({f.name: f for f in seed_files(work, t.seed)})
        for file in (
            "truth.npz",
            "fixed.json",
            "mix.npz",
            "half.npz",
            "oracle.npz",
            "body.npz",
            "range.npz",
            "absbody.npz",
            "log1p_range_bp.npz",
        ):
            files[file] = work / "review" / file
    write_state(folder / "witness.pt", example)
    files.update({k: folder / k for k in ("latest.json", "witness.pt", note["file"])})
    dest = work / "download" / f"clock-four-{t.seed}.tar.gz"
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
            for label in ("training", "score", "curve")
        ],
    ]:
        files[k + ".json"] = review / (k + ".json")
    for seed in CFG["seeds"]:
        key = f"seed-{seed}/latest.json"
        files[key] = work / key
        for arm in ("zero", *ARMS):
            files[f"examples-{seed}-{arm}.npz"] = review / f"{seed}-{arm}-readers.npz"
    for key in ("curves.html", "curves.csv", "trajectory.json"):
        files[key] = work / "download" / key
    dest = work / "download" / "clock-review.tar.gz"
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
            mandate=decision["mandate"],
            conclusions=decision["conclusions"],
            **decision["mandate"],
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
