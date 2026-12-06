"""User-operated CUDA diagnostic. Complete and restore one frozen source at a time."""

import argparse
import gc
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .assets import environment, export_run, release_id, restore_package, verify_package
from .common import ROOT, atomic, digest, exclusive, json_file, read_json
from .data import open_data
from .dataset import snapshot
from .frozen import CFG, PANELS, check_replay, extract, verified_source
from .probe import Reader, fit_reader, predict, shifted_indices
from .scoring import decisions, score, verdict


def product_swap(members, sources):
    product = np.array([sources[s]["product"] for s, _, _ in members])
    order = np.arange(len(members))
    for name in np.unique(product):
        ix = sorted(
            np.flatnonzero(product == name), key=lambda i: tuple(members[i][:2])
        )
        if len(ix) < 2:
            raise ValueError("No same-product input control")
        order[ix] = np.roll(ix, len(ix) // 2)
        for i, j in zip(ix, order[ix]):
            s, a, _ = members[i]
            t, b, _ = members[j]
            if s == t and abs(a - b) < 65:
                raise ValueError("Overlapping wrong-window control")
    return order


def mismatch(data, members):
    other = product_swap(members, snapshot()["files"])
    other = torch.as_tensor(other, device=data["z"].device)
    t, a = data["tick"][:, None, None], data["anchor"][:, None, None]
    # Transfer a donor's normalized path together with its own z; retain recipient's
    # public clock, quote grid and anchor. No actual target price determines the swap.
    ratio = (data["base"][other] / a[other]).log() * a[other] / t[other]
    return dict(data, z=data["z"][other], base=a * (ratio * t / a).exp())


def views_for(model, mode, ev, wrong):
    if mode == "state":
        return dict(
            state=predict(model, ev, mode), wrong_window=predict(model, wrong, mode)
        )
    return dict(
        tokens=predict(model, ev, mode), misaligned=predict(model, ev, "misaligned")
    )


def run_source(name, folder, download, asset_dir, corpus, stats, device, release):
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "restore-receipt.json"
    if done.exists():
        previous = read_json(done)
        if (
            previous["release"] == release
            and digest(folder / "result.json") == previous["result_sha256"]
        ):
            archive = download / previous["package"]
            if verify_package(archive)["verified_sha256"] == previous["sha256"]:
                return read_json(folder / "result.json"), previous
        raise ValueError(f"Completed diagnostic source changed: {name}")
    model, saved = verified_source(name, asset_dir, stats, device)
    fit = read_json(ROOT / "configs/fit.json")
    print(f"{name}: frozen forward on {len(fit['rows'])} fit windows", flush=True)
    train = extract(model, corpus, stats, fit["rows"], fit["tick"], 0, device)
    members = PANELS["decision"]
    ev = extract(model, corpus, stats, members, PANELS["tick_by_source"], 1, device)
    check_replay(ev, saved, name.startswith("P3"))
    del model
    ev["misaligned"] = torch.from_numpy(shifted_indices(ev["wall"].cpu().numpy())).to(
        device
    )
    wrong = mismatch(ev, members)
    arr = {"original": ev["base"].cpu().numpy()}
    heads, traces = {}, {}
    for mode in ("state", "tokens"):
        print(f"{name}: fit {mode} reader ({CFG['steps']} updates)", flush=True)
        reader, traces[mode] = fit_reader(train, mode, device)
        arr.update(views_for(reader, mode, ev, wrong))
        heads[mode] = {k: v.cpu() for k, v in reader.state_dict().items()}
    del reader
    values = {k: ev[k].cpu().numpy() for k in ("truth", "wall", "tick", "anchor")}
    week = saved["week"]
    scores = {
        k: score(
            v, values["truth"], values["wall"], values["anchor"], values["tick"], week
        )
        for k, v in arr.items()
    }
    result = dict(
        source=name,
        source_archive=CFG["assets"][name],
        release=release,
        scores=scores,
        comparisons=decisions(scores),
        fit_trace=traces,
        encoder_updates=0,
        panel=CFG["panel_sha256"],
        environment=environment(),
    )
    json_file(folder / "result.json", result)
    with atomic(folder / "readers.pt") as path:
        torch.save(heads, path)
    with atomic(folder / "prices.npz") as path, path.open("wb") as f:
        np.savez_compressed(
            f, **arr, **values, week=week, source=saved["source"], row=saved["row"]
        )
    # Write the external completion receipt only after a clean extraction & exact reread.
    archive = export_run(folder, download)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        restored = restore_package(archive, Path(tmp) / "restored") / "run"
        loaded = torch.load(
            restored / "readers.pt", map_location="cpu", weights_only=True
        )
        with np.load(restored / "prices.npz", allow_pickle=False) as prices:
            for mode in ("state", "tokens"):
                r = Reader(train, state_only=(mode == "state")).to(device)
                r.load_state_dict(loaded[mode], strict=True)
                for k, v in views_for(r.eval(), mode, ev, wrong).items():
                    np.testing.assert_array_equal(v, prices[k])
    receipt = dict(
        release=release,
        package=archive.name,
        sha256=digest(archive),
        result_sha256=digest(folder / "result.json"),
        restored_prices_exact=True,
    )
    json_file(done, receipt)
    return result, receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        type=Path,
        default=os.getenv("BABEL_CACHE", "/root/autodl-tmp/babel_state_v6"),
    )
    parser.add_argument(
        "--p3",
        type=Path,
        default=os.getenv("BABEL_P3_PACKAGES", "/root/babel-block-experts/download"),
    )
    parser.add_argument(
        "--moe",
        type=Path,
        default=os.getenv("BABEL_MOE_PACKAGES", "/root/babel-embedding-v2/download"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=os.getenv("BABEL_TURN_OUTPUT", "/root/babel-turn-localization"),
    )
    args = parser.parse_args()
    release = release_id()
    for package in ("torch", "numpy", "pyarrow"):
        pin = next(
            line.strip().split("==")[1]
            for line in (ROOT / "requirements.lock").read_text().splitlines()
            if line.startswith(package + "==")
        )
        if version(package).split("+")[0] != pin:
            raise ValueError(f"Expected {package} {pin}")
    if not torch.cuda.is_available() or torch.version.cuda != "12.8":
        raise RuntimeError(
            "This diagnostic uses the original AutoDL CUDA 12.8 environment"
        )
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device("cuda")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(0.85 * min(total, 24 * 2**30) / total)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out / ".diagnostic.lock"):
        for name, pin in CFG["assets"].items():
            package = (args.p3 if name.startswith("P3") else args.moe) / pin["name"]
            if not package.is_file():
                raise FileNotFoundError(f"Original archived model needed: {package}")
        if not (args.cache / "catalogue.json").exists():
            raise FileNotFoundError(
                f"Point BABEL_CACHE at the existing verified minute cache: {args.cache}"
            )
        corpus, stats = open_data(args.cache, Path("/root/autodl-tmp/tqdata_2015"))
        download = out / "download"
        download.mkdir(exist_ok=True)
        runs, receipts = {}, {}
        for name in CFG["assets"]:
            runs[name], receipts[name] = run_source(
                name,
                out / "work" / name,
                download,
                args.p3 if name.startswith("P3") else args.moe,
                corpus,
                stats,
                device,
                release,
            )
            gc.collect()
            torch.cuda.empty_cache()
        decision = verdict(runs)
        json_file(
            download / "turn-localization.json",
            dict(verdict=decision, runs=runs, receipts=receipts, release=release),
        )
        print(decision, flush=True)


if __name__ == "__main__":
    main()
