"""Complete parent+checkpoint packages and a small review that carries no model state."""

import gc
import subprocess
import sys
import tempfile
from pathlib import Path
import torch
from .delivery import package, unpack
from .identity import ROOT, CFG, stamp, save, check, read
from .verify import WORK, archive
from .train import store
from .replay import proof


def witness(folder, net, z, hardware, record, mapping, trial=None):
    priced = {k: v for k, v in mapping.items() if k != "raw_joint"}
    results = proof(net, z, priced)
    runs = {
        name: dict(
            receipt=read(folder / name / "latest.json"), roundtrip=results.get(name)
        )
        for name in mapping
    }
    data = dict(runs=runs, ident=hardware, parent=record["trained"], z=z.cpu())
    if trial:
        data["sample"] = tuple(v.cpu() for v in trial[0])
        runs["joint"]["next"] = trial[1]
    store(folder / "proof.pt", data)
    save(folder / "proof.json", stamp(folder / "proof.pt"))


def clean(folder, public, source=ROOT):
    gc.collect()
    torch.cuda.empty_cache()
    subprocess.run(
        [sys.executable, "-B", "-m", "src.replay", str(folder), str(public)],
        cwd=source,
        check=True,
    )
    r = read(folder / "fresh.json")
    assert r["ok"] and r["proof"] == stamp(folder / "proof.pt")
    return r


def files():
    source = list(read(ROOT / "release.json")["files"]) + [
        "publication.json",
        "delivery-ticks.json",
        "release.json",
    ]
    return {"code/" + k: ROOT / k for k in source}


def reports(parent):
    base = WORK / "formal" / parent
    items = [
        "price.json",
        "signals.json",
        "support.json",
        "support.npz",
        "extra.json",
        "extra.npz",
        "result.json",
        "proof.json",
    ]
    for mode in CFG["modes"]:
        items.extend(
            [mode + "/training.json", mode + "/latest.json", mode + "/curve.csv"]
        )
    return {parent + "/" + s: base / s for s in items}


def common():
    return {k: WORK / k for k in ("verified.json", "plan.json", "plan-receipt.json")}


def publish(parent):
    base = WORK / "formal" / parent
    members = {
        **files(),
        **common(),
        **reports(parent),
        parent + "/proof.pt": base / "proof.pt",
        "parent/" + archive(parent).name: archive(parent),
    }
    for mode in CFG["modes"]:
        ref = read(base / mode / "latest.json")
        p = base / mode / ref["file"]
        check(p, ref)
        members[parent + "/" + mode + "/" + ref["file"]] = p
    out = WORK / "download" / ("cross-path-v1-" + parent + ".tar.gz")
    print("Packing all four checkpoints", parent, flush=True)
    meta = package(out, members)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        unpack(out, meta, folder)
        import tarfile

        # The original parent is protected by its full archive hash.
        with tarfile.open(folder / "parent" / archive(parent).name, "r|gz") as arc:
            for f in arc:
                if f.name == "public.pt":
                    (folder / "public.pt").write_bytes(arc.extractfile(f).read())
                    break
        fresh = clean(folder / parent, folder / "public.pt", folder / "code")
    save(
        base / "export.json",
        dict(
            archive=meta,
            replay=fresh,
            reports={k: stamp(v) for k, v in reports(parent).items()},
        ),
    )
    print("Complete package verified", out, flush=True)


def finish():
    members = common()
    decisions = {}
    for parent in CFG["arms"]:
        base = WORK / "formal" / parent
        record = read(base / "export.json")
        check(WORK / "download" / record["archive"]["name"], record["archive"])
        assert record["replay"]["ok"] and record["replay"]["proof"] == read(
            base / "proof.json"
        )
        for k, v in reports(parent).items():
            check(v, record["reports"][k])
        members.update(reports(parent))
        members[parent + "/export.json"] = base / "export.json"
        decisions[parent] = read(base / "result.json")["result"]
    gates = {
        scope: all(decisions[p][panel]["order_" + name]["pass"] for p in CFG["arms"])
        for scope, panel, name in [
            ("seen", "support", "seen"),
            ("held", "support", "held"),
            ("held_supplement", "extra", "held"),
        ]
    }
    summary = dict(
        arms=decisions, both_seeds=gates, promotion=False, holdout_open=False
    )
    save(WORK / "summary.json", summary)
    members["summary.json"] = WORK / "summary.json"
    out = WORK / "download" / "cross-path-v1-review.tar.gz"
    receipt = package(out, members)
    save(WORK / "complete.json", dict(summary=summary, review=receipt))
    print("Finished", gates, "Review:", out, flush=True)
