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
from .common import release, save_json, sha
from .compare import compare_panel
from .gallery import write_gallery
from .report import example_table, summarize


def cuda_device():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "This frozen-model audit needs the parent's BF16 CUDA environment"
        )
    device = torch.device("cuda")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.9, 28 * (1 << 30) / total), device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return device


def run(parent, output):
    seal = release()
    parent, output = parent.resolve(), output.resolve()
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
            old = read_json(output / "receipt.json")
            if old["identity"] != job or any(
                sha(output / name) != v for name, v in old["files"].items()
            ):
                raise ValueError(
                    "Existing diagnostic output belongs to another run or changed"
                )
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent",
        type=Path,
        default=os.getenv("BABEL_WORK", "/root/babel-single-period-v2"),
    )
    parser.add_argument("--output", type=Path, default="/root/babel-field-readback")
    args = parser.parse_args()
    run(args.parent, args.output)
