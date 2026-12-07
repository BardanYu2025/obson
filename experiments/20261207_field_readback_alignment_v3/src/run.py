"""Run the aligned frozen audit on AutoDL and publish a small human-readable review."""

import argparse
import fcntl
import os
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch

from .align import FIELDS
from .assets import Cache, PROTOCOL, load_models, parent_identity, read_json, read_panel
from .common import ROOT, release, save_json, sha
from .compare import compare_panel
from .gallery import write_gallery
from .report import example_table, summarize


DATA_DISK = Path("/root/autodl-tmp")
TRAINING_DIR = DATA_DISK / "babel-single-period-v3"
PREVIOUS_TRAINING_DIR = DATA_DISK / "babel-single-period-v2"
LEGACY_TRAINING_DIR = Path("/root/babel-single-period-v2")
OUTPUT_DIR = DATA_DISK / "babel-field-readback"


def completed_parent(explicit, candidates):
    required = [
        Path("download/development-decision.json"),
        Path("cache/catalog.json"),
        Path("cache/bars.bin"),
    ]
    for seed in PROTOCOL["seeds"]:
        folder = Path(f"seed-{seed}")
        required.extend(
            folder / name
            for name in (
                "latest.json",
                f"step-{PROTOCOL['steps']}.pt",
                "readers.pt",
                "development/complete.json",
            )
        )
        required.extend(
            folder / "development" / f"prices-{per}.npz" for per in PROTOCOL["panels"]
        )
    paths = (explicit,) if explicit is not None else dict.fromkeys(candidates)
    missing = []
    for path in paths:
        first = next((file for file in required if not (path / file).is_file()), None)
        if first is None:
            return path
        missing.append(f"{path} 缺 {first}")
    raise FileNotFoundError(
        "未找到可重放的两种子训练结果。" + "；".join(missing) + "。"
        "父训练完成后再运行对照，自定义训练目录可用 --parent 指定。"
    )


def verify_existing(output, job):
    receipt = read_json(output / "receipt.json")
    previous_release = read_json(ROOT / "experiment.json")["predecessor"][
        "release_sha256"
    ]
    accepted = [
        {**job, "release": seal}
        for seal in (
            job["release"],
            previous_release,
            *PROTOCOL["compatible_earlier_diagnostic_releases"],
        )
    ]
    expected = {"summary.json", "field-readback-review.tar.gz"}
    for seed in PROTOCOL["seeds"]:
        for period in PROTOCOL["panels"]:
            name = f"seed-{seed}-{period}m"
            expected.update(
                (f"example-{name}.csv", f"example-{name}.html", f"details/{name}.npz")
            )
    files = receipt["files"]
    if (
        receipt["identity"] not in accepted
        or set(files) != expected
        or any(
            not (output / name).is_file() or sha(output / name) != wanted
            for name, wanted in files.items()
        )
    ):
        raise ValueError("Existing diagnostic output belongs to another run or changed")


def cuda_device():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "This frozen-model audit needs the parent's BF16 CUDA environment"
        )
    device = torch.device("cuda", torch.cuda.current_device())
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.9, 28 * (1 << 30) / total), device)
    print(f"Readback CUDA device {device}", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return device


def run(parent, output):
    seal = release()
    parent, output = parent.resolve(), output.resolve()
    print(f"训练权重读取目录 {parent}\n逐根结果写入目录 {output}", flush=True)
    identity = parent_identity(parent)
    records = {
        str(s): sha(parent / f"seed-{s}/development/complete.json")
        for s in PROTOCOL["seeds"]
    }
    job = {"release": seal, "parent": identity, "development_receipts": records}
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "receipt.json").is_file():
            verify_existing(output, job)
            print(
                "Verified completed review",
                output / "field-readback-review.tar.gz",
                flush=True,
            )
            return
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("Choose a new or empty diagnostic output directory")
        device = cuda_device()
        print("Verifying frozen market cache", flush=True)
        cache = Cache(parent / "cache")
        with tempfile.TemporaryDirectory(
            dir=output.parent, prefix=".field-readback-"
        ) as temp:
            dest = Path(temp) / "result"
            details = dest / "details"
            details.mkdir(parents=True)
            summary = {
                "identity": job,
                "cuda": torch.cuda.get_device_name(device),
                "torch": str(torch.__version__),
                "mode": "development diagnostics only; no fitting or selection",
                "turn_probability_order": ["other", "peak", "valley"],
                "seeds": {},
            }
            for seed in PROTOCOL["seeds"]:
                model, reader, complete = load_models(parent, identity, seed, device)
                result = {}
                for period_name, spec in PROTOCOL["panels"].items():
                    period = int(period_name)
                    print(
                        f"Seed {seed}, {period} min: comparing all {spec['windows']} archived windows",
                        flush=True,
                    )
                    panel, raw, donors = read_panel(
                        parent / f"seed-{seed}/development", cache, period, complete
                    )
                    data, replay = compare_panel(
                        model, reader, panel, raw, donors, period, device
                    )
                    result[period_name] = {
                        "price_replay": replay,
                        "example_index": spec["example_index"],
                        "parent_prices_sha256": complete["outputs"][
                            f"prices-{period}.npz"
                        ],
                        **summarize(data),
                    }
                    name = f"seed-{seed}-{period}m"
                    np.savez_compressed(
                        details / f"{name}.npz",
                        **data,
                        field_names=FIELDS,
                        lag=np.arange(511, -1, -1),
                    )
                    example_table(
                        dest / f"example-{name}.csv",
                        data,
                        spec["example_index"],
                        seed,
                        period,
                    )
                    write_gallery(
                        dest / f"example-{name}.html",
                        data,
                        spec["example_index"],
                        seed,
                        period,
                    )
                    del data, raw, donors, panel
                summary["seeds"][str(seed)] = {
                    "checkpoint_sha256": complete["checkpoint"],
                    "reader_sha256": complete["readers"],
                    "periods": result,
                }
                del model, reader
            save_json(dest / "summary.json", summary)
            with tarfile.open(
                dest / "field-readback-review.tar.gz", "w:gz", compresslevel=6
            ) as tar:
                for src in [
                    dest / "summary.json",
                    *sorted(dest.glob("example-*.csv")),
                    *sorted(dest.glob("example-*.html")),
                ]:
                    tar.add(src, arcname=src.name, recursive=False)
            members = {
                str(f.relative_to(dest)): sha(f)
                for f in sorted(dest.rglob("*"))
                if f.is_file()
            }
            save_json(dest / "receipt.json", {"identity": job, "files": members})
            os.replace(dest, output)
    print("Review to download:", output / "field-readback-review.tar.gz", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent",
        type=Path,
        help="已完成两种子开发评分的训练目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help=f"逐根结果目录，默认 {OUTPUT_DIR}",
    )
    args = parser.parse_args()
    candidates = [TRAINING_DIR]
    configured = os.getenv("BABEL_WORK")
    if configured:
        candidates.append(Path(configured))
    candidates.extend((PREVIOUS_TRAINING_DIR, LEGACY_TRAINING_DIR))
    parent = completed_parent(args.parent, candidates)
    run(parent, args.output)


if __name__ == "__main__":
    main()
