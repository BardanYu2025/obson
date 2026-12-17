from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing as mp
import json
import time
import numpy as np
import torch
from .model import Learner
from .stream import data
from .assess import fresh, analytic, direct, interval, readback, held_accuracy, rolling

ROOT = Path(__file__).resolve().parents[1]
LARGE = dict(d=256, heads=8, depth=8)
STEPS = 320
WEIGHT = (1.0, 0.08, 1.0, 0.4, 1.0)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def ready():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    if np.__version__ != "2.3.3" or torch.__version__.split("+")[0] != "2.8.0":
        raise ValueError("versions")
    f = ROOT / "release.json"
    for k, h in json.loads(f.read_text())["files"].items():
        if sha(ROOT / k) != h:
            raise ValueError(k)
    return sha(f)


def fingerprint(net):
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def train_step(net, opt, items, on, check):
    opt.zero_grad(set_to_none=True)
    losses = net.terms(*items, on)
    obj = losses @ losses.new_tensor(WEIGHT)
    if not torch.isfinite(obj):
        raise ValueError("invalid")
    audit = {}
    if check:
        block = list(net.state.blocks.parameters())
        gradients = []
        for v in losses:
            row = torch.autograd.grad(v, block, retain_graph=True)
            gradients.append(torch.cat([w.flatten() for w in row]))
        g = torch.stack(gradients)
        norms = g.norm(dim=1)
        if (
            (norms[:4] <= 0).any()
            or not torch.isfinite(norms).all()
            or bool(norms[4] > 0) != on
        ):
            raise ValueError("gradient route")
        audit["norms"] = norms.tolist()
        unit = g / norms[:, None].clamp_min(1.0e-12)
        audit["cosine"] = (unit @ unit.T).tolist()
    obj.backward()
    if check:
        v = [float(layer.proj.weight.grad.norm()) for layer in net.state.blocks]
        if min(v) <= 0:
            raise ValueError("time")
        audit["layers"] = v
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    return [*losses.detach().tolist(), float(norm)], audit


def reload_model(model, kwargs):
    import io

    f = io.BytesIO()
    torch.save(model.state_dict(), f)
    f.seek(0)
    new = Learner(**kwargs)
    new.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
    if fingerprint(model) != fingerprint(new):
        raise ValueError("roundtrip")
    return new.eval()


def full():
    torch.manual_seed(9881)
    n = Learner(**LARGE)
    obj = torch.optim.AdamW(n.parameters(), lr=0.0002, foreach=False)
    before, audit = train_step(
        n, obj, data(np.random.default_rng(58278), 2), True, True
    )
    net = reload_model(n, LARGE)
    return dict(
        loss=before,
        params=sum(p.numel() for p in net.parameters()),
        encoder_and_decoder=sum(p.numel() for p in net.state.parameters()),
        audit=audit,
        prices=readback(net.state, data(np.random.default_rng(980), 4)[1]),
    )


def paired(seed, folder):
    ready()
    bank = fresh(256)
    arrays = analytic(bank)
    raw = data(np.random.default_rng(534891), 64)[1]
    blind = torch.cat(
        [data(np.random.default_rng(47068 + i), 16)[1] for i in range(32)]
    )
    records = {}

    def assess(label, model):
        state = model.state
        arrays[label] = direct(state, bank)
        arrays[label + "_held"] = held_accuracy(model, blind)
        arrays[label + "_adjacent"] = rolling(state, 719510)
        records[label] = dict(
            direct=arrays[label].mean(1).tolist(),
            mean=float(arrays[label].mean()),
            held=float(arrays[label + "_held"].mean()),
            rolling=float(arrays[label + "_adjacent"].mean()),
            prices=readback(state, raw),
        )

    for label, on in [("blocked", False), ("joint", True)]:
        torch.manual_seed(seed)
        net = Learner()
        init = fingerprint(net)
        if not on:
            assess("initial", net)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.0013, weight_decay=0.01, foreach=False
        )
        rng = np.random.default_rng(571217)
        history = []
        audit = []
        h = hashlib.sha256()
        start = time.monotonic()
        for i in range(STEPS):
            items = data(rng, 6)
            for x in items[:2]:
                h.update(x.numpy().tobytes())
            h.update(bytes([items[2]]))
            scores, check = train_step(net, opt, items, on, i in (0, 159, 319))
            history.append(scores)
            if check:
                audit.append(check)
        elapsed = time.monotonic() - start
        print(seed, label, "training completed", flush=True)
        restored = reload_model(net, {})
        assess(label, restored)
        arrays[label + "_trace"] = np.array(history)
        restored.state.blocks = torch.nn.Identity()
        local = direct(restored.state, bank)
        arrays[label + "_local"] = local
        records[label]["local"] = local.mean(1).tolist()
        records[label].update(
            seconds=elapsed,
            init=init,
            final=fingerprint(net),
            exposure=h.hexdigest(),
            audit=audit,
        )
        print(seed, label, records[label]["direct"], records[label]["held"], flush=True)
    for k in ("init", "exposure"):
        assert records["joint"][k] == records["blocked"][k]
    assert np.array_equal(arrays["joint_trace"][0, :5], arrays["blocked_trace"][0, :5])
    measures = {}
    for label in ("joint", "blocked"):
        diff = {
            k: interval((arrays[label] - arrays[k]).mean(0))
            for k in ("initial", "blocked", "fixed", "raw", "same")
        }
        order = records[label]["direct"]
        good = (
            min(order) >= 0.45
            and np.mean(order) >= 0.65
            and diff["initial"][0] >= 0.05
            and diff["initial"][1] > 0
            and records[label]["held"] >= 0.55
            and records[label]["rolling"] > 0
        )
        measures[label] = dict(mean_change=diff, base_eligible=bool(good))
    gain = measures["joint"]["mean_change"]["blocked"]
    measures["extra"] = bool(
        measures["joint"]["base_eligible"]
        and gain[0] >= 0.02
        and gain[1] > 0
        and np.min(arrays["joint"].mean(1) - arrays["blocked"].mean(1)) >= -0.05
    )
    f = folder / f"seed-{seed}.npz"
    np.savez_compressed(f, **arrays)
    return dict(
        seed=seed,
        raw_sha256=sha(f),
        records=records,
        results=measures,
        comparators={k: arrays[k].mean(1).tolist() for k in ["fixed", "raw", "same"]},
    )


def main():
    digest = ready()
    folder = ROOT / "runs/screen"
    folder.mkdir(exist_ok=False, parents=True)
    test = full()
    print("full smoke", test["params"], test["prices"], flush=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        jobs = [ex.submit(paired, i, folder) for i in (50, 51)]
        result = [job.result() for job in jobs]
    flags = {
        k: all(t["results"][k]["base_eligible"] for t in result)
        for k in ("blocked", "joint")
    }
    flags["extra"] = all(t["results"]["extra"] for t in result)
    out = dict(
        release=digest, smoke=test, seeds=result, qualified=flags, synthetic=True
    )
    (folder / "results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(flags)


if __name__ == "__main__":
    main()
