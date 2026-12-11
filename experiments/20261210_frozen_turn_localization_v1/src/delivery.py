"""A readable aligned case table, compact decision and independently verifiable probe bundle."""

import csv
import gzip
import hashlib
import io
import json
import tarfile

import numpy as np

from .common import ROOT, atomic, save_json, sha
from .scoring import STAGES, turns


def case_table(work, target):
    keys = ("truth", *STAGES)
    columns = [
        "seed",
        "panel_row",
        "contract",
        "shanghai",
        "position_1based",
        "lag",
        "market_block",
    ]
    for name in keys:
        columns.extend([name + "_left_bp", name + "_right_bp", name + "_class"])
    with (
        atomic(target) as tmp,
        tmp.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as out,
    ):
        writer = csv.writer(out)
        writer.writerow(columns)
        for seed in (42, 43):
            with np.load(work / f"seed-{seed}/paired.npz", allow_pickle=False) as f:
                data = {
                    k: f[k]
                    for k in (*keys, "panel_row", "contract", "time", "lag", "block")
                }
            calls = {k: turns(data[k])[0] for k in keys}
            for i, row in enumerate(data["panel_row"]):
                for j, lag in enumerate(data["lag"]):
                    stamp = str(np.datetime64(int(data["time"][i, j]), "m"))
                    fields = [
                        seed,
                        row,
                        data["contract"][i],
                        stamp,
                        512 - lag,
                        lag,
                        data["block"][i],
                    ]
                    for k in keys:
                        fields.extend(
                            [
                                round(data[k][i, j], 6),
                                round(data[k][i, j + 1], 6),
                                int(calls[k][i, j]),
                            ]
                        )
                    writer.writerow(fields)


def export(work, identity):
    download = work / "download"
    download.mkdir(exist_ok=True)
    scores = {
        str(s): json.loads((work / f"seed-{s}/scores.json").read_text())
        for s in (42, 43)
    }
    with (
        np.load(work / "seed-42/paired.npz", allow_pickle=False) as a,
        np.load(work / "seed-43/paired.npz", allow_pickle=False) as b,
    ):
        for key in (
            "truth",
            "donor_truth",
            "addresses",
            "donors",
            "panel_row",
            "time",
            "lag",
            "block",
            "contract",
            "product",
            "packed",
            "wrong_packed",
        ):
            np.testing.assert_array_equal(
                a[key], b[key], err_msg=f"Seeds disagree on {key}"
            )
    labels = [s["verdict"] for s in scores.values()]
    outcome = labels[0] if labels[0] == labels[1] else "seeds_disagree"
    meanings = {
        "local_to_last": "局部三根可读，首个有配对证据的下降出现在整窗汇总处。",
        "last_to_z": "末行 1024 维仍可读，首个有配对证据的下降出现在投影至 768 维时。",
        "z_to_decoder": "768 维由新读出能读准，原解码输出明显下降。",
        "all_readable": "四处均达到本次读准标准。",
        "control_inconclusive": "校准对照未通过，逐层归因证据不足。",
        "nonmonotone": "后一级重新读准，无法按顺序指定单一失准环节。",
        "no_reliable_local_read": "本读法从局部层起就未能可靠读准，尚不能定位汇总或投影。",
        "boundary_inconclusive": "首次未达线处的配对差异不足以定位。",
        "seeds_disagree": "两种子的首个失准位置或证据状态不同，暂不能共同归因。",
    }
    decision = {
        "identity": identity,
        "verdict": outcome,
        "interpretation": meanings[outcome],
        "supported_transitions_in_both_seeds": [
            key
            for key in scores["42"]["transitions"]
            if all(
                result["controls_ok"] and result["transitions"][key]["supported_drop"]
                for result in scores.values()
            )
        ],
        "seeds": scores,
        "parent_updates": 0,
        "final_split_opened": False,
        "scope": "One-minute native lags 65..256. Readability under the sealed probe and matched controls.",
    }
    save_json(download / "turn-localization.json", decision)
    case_table(work, download / "centers.csv.gz")
    members = {
        "turn-localization.json": download / "turn-localization.json",
        "centers.csv.gz": download / "centers.csv.gz",
        "identity.json": work / "identity.json",
    }
    release = json.loads((ROOT / "release.json").read_text())
    for name in ["release.json", *release["files"]]:
        members["experiment/" + name] = ROOT / name
    for seed in (42, 43):
        for name in (
            "complete.json",
            "scores.json",
            "paired.npz",
            "readouts.pt",
            "replay.json",
        ):
            rel = f"seed-{seed}/{name}"
            members[rel] = work / rel
    digests = {k: sha(p) for k, p in members.items()}
    path = download / "turn-localization-review.tar.gz"
    receipt = download / (path.name + ".json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["members"] != digests or sha(path) != old["sha256"]:
            raise ValueError(
                "Published diagnostic bundle no longer matches its receipt"
            )
        return path, outcome
    manifest = work / "members.json"
    save_json(manifest, digests)
    members["members.json"] = manifest
    with atomic(path) as tmp:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
            for name, p in members.items():
                tar.add(p, arcname=name, recursive=False)
        expected = {**digests, "members.json": sha(manifest)}
        with tarfile.open(tmp, "r|gz") as tar:
            for item in tar:
                if not item.isfile() or item.name not in expected:
                    raise ValueError("Unexpected diagnostic archive member")
                with tar.extractfile(item) as stream:
                    if hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest() != expected.pop(item.name):
                        raise ValueError("Diagnostic archive member changed")
        if expected:
            raise ValueError("Diagnostic archive incomplete")
    save_json(
        receipt,
        {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha(path),
            "members": digests,
            "off_instance_receipt": False,
        },
    )
    return path, outcome
