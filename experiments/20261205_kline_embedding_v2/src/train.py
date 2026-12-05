"""Single-GPU paired training, recovery, full-panel scoring and package replay."""

import argparse
import gc
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .assets import (
    environment,
    release_id,
    save_checkpoint,
    load_checkpoint,
    stage_export,
    restore_package,
)
from .common import ROOT, atomic, digest, exclusive, identity, json_file, read_json
from .data import open_data, tensor_batch
from .evaluation import decide, evaluate
from .gallery import write_gallery
from .model import Embedding
from .sampling import TrainingCorpus
from .training import device_stats, draw_step, make_optimizer, update

CFG = read_json(ROOT / "configs/design.json")
TARGETS = read_json(ROOT / "configs/fit_targets.json")
REF = read_json(ROOT / "configs/reference.json")
GIB = 1024**3


def panel_fingerprint(values):
    h = hashlib.sha256()
    for key in REF["panel_keys"]:
        a = np.ascontiguousarray(values[key])
        h.update(key.encode())
        h.update(a.dtype.str.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError("The training entrypoint requires AutoDL CUDA.")
    import pyarrow

    versions = (
        torch.__version__.split("+")[0],
        np.__version__,
        pyarrow.__version__,
        torch.version.cuda,
    )
    if versions != ("2.8.0", "2.3.3", "26.0.1", "12.8"):
        raise RuntimeError(f"Unexpected environment {versions}. See requirements.lock.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    # The interval bias needs gradients. Use the deterministic SDPA math kernel on all CUDA cards.
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    free, total = torch.cuda.mem_get_info()
    budget = min(CFG["memory_limit_gib"] * GIB, total) * CFG["memory_fraction"]
    torch.cuda.set_per_process_memory_fraction(budget / total)
    print(
        f"CUDA {torch.cuda.get_device_name()}; total {total / GIB:.1f} GiB; allocator cap {budget / GIB:.1f} GiB; free {free / GIB:.1f} GiB",
        flush=True,
    )
    return torch.device("cuda")


def network(arm, seed, stats, device):
    model = Embedding(arm, stats, seed).to(device)
    return model, make_optimizer(model)


def save_prices(path, data):
    with atomic(path) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)


def audit_gradients(model, loads):
    groups = dict(
        price_input=model.price,
        activity_input=model.activity,
        sem=model.semantic,
        dyn=model.dynamic,
        local=model.local,
        level=model.level,
        path=model.path,
        body_wicks=model.shape,
        volume=model.quantity,
        description=model.description,
        delta=model.innovation,
    )
    inactive = set()
    for layer_id, i in enumerate((2, 5)):
        ff = model.layers[i].ff
        if hasattr(ff, "experts"):
            groups[f"router_{i}"] = ff.router
            for n, expert in enumerate(ff.experts):
                groups[f"expert_{i}_{n}"] = expert
                if loads[layer_id][n] == 0:
                    inactive.add(f"expert_{i}_{n}")
    norms = {}
    for name, mod in groups.items():
        norm = (
            sum(
                float(p.grad.detach().float().square().sum())
                for p in mod.parameters()
                if p.grad is not None
            )
            ** 0.5
        )
        norms[name] = norm
        if not np.isfinite(norm) or (norm <= 0 and name not in inactive):
            raise ValueError(f"Missing/nonfinite gradient: {name}")
    return norms


def probe_one(arm, stats, tensors, batches, micro, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, opt = network(arm, 42, stats, device)
    samples = []
    for step, items in enumerate(batches, start=1):
        torch.cuda.synchronize()
        start = time.monotonic()
        report = update(model, opt, items, tensors, step, CFG, micro, device)
        torch.cuda.synchronize()
        samples.append(time.monotonic() - start)
    model.eval()
    with torch.no_grad():
        b = tensor_batch([items["delta"][0].primary], device)
        anchor = torch.tensor(
            [items["delta"][0].anchor], device=device, dtype=torch.float64
        )
        query = b["query"]
        z, _ = model.encode(b)
        expected = model.prices(z, query, anchor)
        cpu_state = z.cpu().clone()
        del b, z
        restored = model.prices(cpu_state.to(device), query, anchor)
        torch.testing.assert_close(restored, expected, atol=0, rtol=0)
        if cpu_state.nbytes != 3072 or not torch.isfinite(restored).all():
            raise ValueError("Broken state-only readout")
    return dict(
        micro=micro,
        restored_state_bytes=cpu_state.nbytes,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        seconds_per_update=samples,
        parameters=sum(p.numel() for p in model.parameters()),
        gradients=audit_gradients(model, report["load"]),
        last=report,
    )


def preflight(work, release, corpus, stats, tensors, device):
    path = work / "preflight.json"
    hardware = environment()
    if path.exists():
        proof = read_json(path)
        if proof["release"] != release or proof["environment"] != hardware:
            raise ValueError(
                "Preflight identity changed; use a separate work directory"
            )
        return proof
    batches, exposures, seconds, horizon_counts = [], [], [], []
    for step in (1, 2):
        started = time.monotonic()
        items, signature = draw_step(
            corpus, stats, 42, step, count=CFG["primary_per_task"]
        )
        seconds.append(time.monotonic() - started)
        batches.append(items)
        exposures.append(signature)
        horizon_counts.append(
            np.bincount([item.horizon for item in items["desc"]], minlength=3).tolist()
        )
    preparation_seconds = sum(seconds) / len(seconds)
    for micro in CFG["micro_candidates"]:
        tests = {}
        try:
            for arm in CFG["arms"]:
                print(
                    f"Preflight {arm}: 96 views, two full optimizer updates, primary micro={micro}",
                    flush=True,
                )
                tests[arm] = probe_one(arm, stats, tensors, batches, micro, device)
                row = tests[arm]
                print(
                    f"{arm} peak reserved {row['peak_reserved'] / GIB:.2f} GiB; "
                    f"allocated {row['peak_allocated'] / GIB:.2f} GiB; "
                    f"second full update {row['seconds_per_update'][-1]:.2f} s",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(
                f"CUDA out of memory at micro={micro}; retrying both arms", flush=True
            )
        if len(tests) == 2:
            proof = dict(
                release=release,
                environment=hardware,
                micro=micro,
                benchmark=tests,
                step_exposures=exposures,
                description_counts=horizon_counts,
            )
            estimate = (
                sum(
                    t["seconds_per_update"][-1] + preparation_seconds
                    for t in tests.values()
                )
                * len(CFG["seeds"])
                * CFG["steps"]
                / 3600
            )
            proof.update(
                batch_preparation_seconds=preparation_seconds,
                estimated_matrix_hours_excluding_io=estimate,
            )
            json_file(path, proof)
            print(
                f"Common micro={micro}; four-run training estimate {estimate:.1f} hours before checkpointing/evaluation/export",
                flush=True,
            )
            return proof
        gc.collect()
        torch.cuda.empty_cache()
    raise RuntimeError("Neither arm pair fits even micro=1 under the memory ceiling")


def write_scores(folder, model, corpus, stats, device):
    scores, data = evaluate(model, corpus, stats, CFG, device)
    if panel_fingerprint(data) != REF["panel_sha256"]:
        raise ValueError(
            "Panel addresses, actual prices, anchors, or tick units differ from P3"
        )
    save_prices(folder / "endpoint-evidence.npz", data)
    json_file(folder / "scores.json", scores)
    return scores


def train_arm(folder, arm, seed, release, proof, corpus, stats, tensors, device):
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(
        arm=arm,
        seed=seed,
        release=release,
        micro=proof["micro"],
        environment=proof["environment"],
    )
    rid = identity(meta)
    if (folder / "run.json").exists():
        if read_json(folder / "run.json") != meta:
            raise ValueError("Run identity changed")
    elif any(folder.iterdir()):
        raise ValueError("Unidentified nonempty run directory")
    else:
        json_file(folder / "run.json", meta)
    marker = folder / "complete.json"
    if marker.exists():
        saved = read_json(marker)
        idx = read_json(folder / "checkpoints.json")["last"]
        if (
            saved["run"] != rid
            or saved["steps"] != CFG["steps"]
            or idx["step"] != CFG["steps"]
            or digest(folder / idx["path"]) != idx["sha256"]
            or digest(folder / "scores.json") != saved["scores"]
            or digest(folder / "endpoint-evidence.npz") != saved["prices"]
        ):
            raise ValueError("Damaged completed run")
        return saved
    model, opt = network(arm, seed, stats, device)
    step = 0
    ledger = {"exposure": identity([]), "elapsed_seconds": 0.0, "progress": []}
    if (folder / "checkpoints.json").exists():
        step, ledger = load_checkpoint(folder, "last", model, opt, rid)
        print(f"Resumed {folder.name} from {step}/{CFG['steps']}", flush=True)
    saved_seconds = ledger["elapsed_seconds"]
    start = time.monotonic()
    for index in range(step + 1, CFG["steps"] + 1):
        if shutil.disk_usage(folder).free < 2 * GIB:
            raise OSError("Less than 2 GiB free in working directory")
        if saved_seconds + time.monotonic() - start >= CFG["wall_hours_per_arm"] * 3600:
            raise TimeoutError("Registered active training time capped for this arm")
        items, signature = draw_step(
            corpus, stats, seed, index, count=CFG["primary_per_task"]
        )
        if (
            seed == 42
            and index <= 2
            and signature != proof["step_exposures"][index - 1]
        ):
            raise ValueError(
                "Training examples differ from the corresponding preflight step"
            )
        report = update(model, opt, items, tensors, index, CFG, proof["micro"], device)
        ledger["exposure"] = identity([ledger["exposure"], signature])
        ledger["elapsed_seconds"] = saved_seconds + time.monotonic() - start
        if index == 1 or index % CFG["progress_every"] == 0:
            ledger["progress"].append(dict(step=index, **report))
            print(
                f"{folder.name} {index}/{CFG['steps']} loss={report['loss']:.4f} grad={report['grad']:.3g} elapsed={ledger['elapsed_seconds'] / 3600:.2f}h",
                flush=True,
            )
        if index % 512 == 0 or index == CFG["steps"]:
            monitor, _ = evaluate(
                model,
                corpus,
                stats,
                CFG,
                device,
                read_json(ROOT / "configs/fit_monitor.json"),
                split=0,
            )
            json_file(folder / f"fit-monitor-{index:05d}.json", monitor)
            print(
                f"{folder.name} FIT monitor {index}: four={monitor['four_hits']}/{monitor['bars']} interior={monitor['interior']['hits']}/{monitor['interior']['turns']} joint_four_and_turn={monitor['interior']['price_at_turn']['center_four_hits']}",
                flush=True,
            )
        if index % CFG["save_every"] == 0 or index == CFG["steps"]:
            save_checkpoint(folder, model, opt, index, ledger, rid)
    write_scores(folder, model, corpus, stats, device)
    complete = dict(
        run=rid,
        steps=CFG["steps"],
        exposure=ledger["exposure"],
        elapsed_seconds=ledger["elapsed_seconds"],
        prices=digest(folder / "endpoint-evidence.npz"),
        scores=digest(folder / "scores.json"),
    )
    json_file(marker, complete)
    return complete


def replay(folder, corpus, stats, device):
    meta = read_json(folder / "run.json")
    if release_id(False)["release_sha256"] != meta["release"]["release_sha256"]:
        raise ValueError("Restored release does not match source model")
    model, _ = network(meta["arm"], meta["seed"], stats, device)
    step, _ = load_checkpoint(folder, "last", model, None, identity(meta))
    if step != CFG["steps"]:
        raise ValueError("Replay needs a finished checkpoint")
    score, data = evaluate(model, corpus, stats, CFG, device)
    if score != read_json(folder / "scores.json"):
        raise ValueError("Clean replay score mismatch")
    with np.load(folder / "endpoint-evidence.npz", allow_pickle=False) as archived:
        for k, v in data.items():
            np.testing.assert_array_equal(v, archived[k])
    print("Restored state and entire price panel match", flush=True)


def export_and_replay(folder, download, cache, raw):
    receipt = stage_export(folder, download, "complete.json")
    record = folder / "replay-receipt.json"
    if record.exists() and read_json(record)["sha256"] == receipt["verified_sha256"]:
        return read_json(record)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        restored = restore_package(receipt["file"], Path(tmp) / "restored")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.train",
                "replay",
                "--run",
                str(restored / "run"),
                "--cache",
                str(cache),
                "--data-root",
                str(raw),
            ],
            cwd=restored / "experiment",
            check=True,
        )
    proof = dict(
        name=Path(receipt["file"]).name,
        sha256=receipt["verified_sha256"],
        restored_scores_match=True,
    )
    json_file(record, proof)
    return proof


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("preflight", "matrix", "replay"), default="matrix", nargs="?"
    )
    for name, env, default in (
        ("cache", "BABEL_CACHE", "/root/autodl-tmp/babel_state_v6"),
        ("data-root", "BABEL_DATA_ROOT", "/root/autodl-tmp/tqdata_2015"),
        ("work", "BABEL_EMBED_WORK", "/root/babel-embedding-v2/work"),
        ("download", "BABEL_EMBED_DOWNLOAD", "/root/babel-embedding-v2/download"),
    ):
        parser.add_argument(
            "--" + name, type=Path, default=Path(os.environ.get(env, default))
        )
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    device = setup()
    release = release_id(args.action != "replay")
    print("Verifying dataset cache and frozen input identities", flush=True)
    corpus, stats = open_data(args.cache, args.data_root)
    if args.action == "replay":
        if args.run is None:
            parser.error("replay requires --run")
        replay(args.run, corpus, stats, device)
        return

    def stopping(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stopping)
    work = args.work.resolve()
    download = args.download.resolve()
    if work.is_relative_to(download) or download.is_relative_to(work):
        raise ValueError("Use separate non-nested work and download directories")
    download.mkdir(parents=True, exist_ok=True)
    tensors = device_stats(stats, TARGETS, device)
    with exclusive(work / ".matrix.lock"):
        print("Indexing eligible training endpoints for each task", flush=True)
        corpus = TrainingCorpus(corpus, TARGETS["ticks"])
        if corpus.summary() != read_json(ROOT / "configs/training_pools.json"):
            raise ValueError(
                "Task-qualified training pools differ from the frozen inventory"
            )
        proof = preflight(work, release, corpus, stats, tensors, device)
        json_file(download / "embedding-preflight.json", proof)
        if args.action == "preflight":
            return
        packages, scores, prices, completed = {}, {}, {}, {}
        for seed in CFG["seeds"]:
            chains = []
            for arm in CFG["arms"]:
                name = f"{arm}-{seed}"
                folder = work / "runs" / name
                print(f"Starting {name}", flush=True)
                try:
                    complete = train_arm(
                        folder,
                        arm,
                        seed,
                        release,
                        proof,
                        corpus,
                        stats,
                        tensors,
                        device,
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
                    packages[name] = export_and_replay(
                        folder, download, args.cache.resolve(), args.data_root.resolve()
                    )
                except (Exception, KeyboardInterrupt) as exc:
                    mark = f"interruption-{time.time_ns()}.json"
                    message = dict(
                        run=name, release=release, error=f"{type(exc).__name__}: {exc}"
                    )
                    json_file(download / mark, message)
                    if (folder / "checkpoints.json").exists() and not (
                        folder / "complete.json"
                    ).exists():
                        json_file(folder / mark, message)
                        stage_export(
                            folder, download, mark, "interruption-receipt.json"
                        )
                    raise
                scores[name] = read_json(folder / "scores.json")
                completed[name] = complete
                chains.append(complete["exposure"])
                with np.load(
                    folder / "endpoint-evidence.npz", allow_pickle=False
                ) as data:
                    if panel_fingerprint(data) != REF["panel_sha256"]:
                        raise ValueError("Final price panel mismatch")
                    for k in REF["panel_keys"]:
                        if k not in prices:
                            prices[k] = data[k]
                    prices[name] = data["price"]
            if chains[0] != chains[1]:
                raise ValueError("Paired arms used different examples or augmentations")
        path = download / "embedding-prices.npz"
        save_prices(path, prices)
        gallery = download / "embedding-comparison.svg"
        write_gallery(gallery, prices)
        result = decide(scores, REF["scores"], CFG)
        result.update(
            release=release,
            completed=completed,
            packages=packages,
            scores=scores,
            prices_sha256=digest(path),
            chart_sha256=digest(gallery),
            reference_sha256=REF["prices_sha256"],
            reference_turn_price={
                seed: {
                    k: {
                        "turns": baseline[k]["turns"],
                        "hits": baseline[k]["hits"],
                        **baseline[k]["price_at_turn"],
                    }
                    for k in ("interior", "seam")
                }
                for seed, baseline in REF["scores"].items()
            },
            panel_sha256=REF["panel_sha256"],
        )
        json_file(download / "embedding-decision.json", result)
        print("Development verdict:", result["decision"], flush=True)


if __name__ == "__main__":
    main()
