from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing as mp
import json
import time
import numpy as np
import torch
from .model import Learner
from . import model as mechanism
from .stream import data
from .assess import fresh, analytic, direct, interval, readback, analogues, analog_data

ROOT = Path(__file__).resolve().parents[1]
LARGE = dict(d=256, heads=8, depth=8)
STEPS = 320
WEIGHT = (1.0, 0.08, 1.0, 0.4, 0.5, 1.0)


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
        block = list(net.state.blocks.parameters()) or list(net.state.inp.parameters())
        gradients = []
        for v in losses:
            row = torch.autograd.grad(v, block, retain_graph=True)
            gradients.append(torch.cat([w.flatten() for w in row]))
        g = torch.stack(gradients)
        norms = g.norm(dim=1)
        if (
            (norms[:5] <= 0).any()
            or not torch.isfinite(norms).all()
            or bool(norms[5] > 0) != on
        ):
            raise ValueError("gradient route")
        audit["norms"] = norms.tolist()
        unit = g / norms[:, None].clamp_min(1.0e-12)
        audit["cosine"] = (unit @ unit.T).tolist()
    obj.backward()
    if check:
        v = [float(layer.proj.weight.grad.norm()) for layer in net.state.blocks]
        if v and min(v) <= 0:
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
        n, obj, data(np.random.default_rng(58278), 4), True, True
    )
    net = reload_model(n, LARGE)
    return dict(
        loss=before,
        params=sum(p.numel() for p in net.parameters()),
        encoder_and_decoder=sum(p.numel() for p in net.state.parameters()),
        audit=audit,
        prices=readback(net.state, data(np.random.default_rng(980), 4)[1]),
    )


def trial(seed, d, mode):
    mechanism.READ = mode
    checksums = json.loads((ROOT / "configs/check.json").read_text())[str(seed)]
    ready()
    records = {}
    bank = fresh(192)
    prices = data(np.random.default_rng(97041), 64)[1]
    obs = analog_data(400)
    arrays = analytic(bank)
    for ref in ("signed", "pool"):
        arrays[ref + "_rel"] = analogues(ref, obs)

    def assess(label, model):
        net = model.state
        a = arrays[label] = direct(net, bank)
        r = arrays[label + "_rel"] = analogues(net, obs)
        records[label] = dict(
            scores=a.mean(1).tolist(),
            relation=r.mean(1).tolist(),
            price=readback(net, prices),
        )

    for label in ["match", "both", "local"]:
        torch.manual_seed(seed)
        net = Learner()
        base = fingerprint(net)
        if label == "match":
            assess("zero", net)
        if mode == "mix" and label == "match":
            for read in ("fixed", "learned"):
                mechanism.READ = read
                assess("zero_" + read, net)
            mechanism.READ = mode
        if label == "local":
            net.state.blocks = torch.nn.Sequential()
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.0013, weight_decay=0.01, foreach=False
        )
        rng = np.random.default_rng(846856)
        history = []
        audit = []
        h = hashlib.sha256()
        t = time.perf_counter()
        for i in range(STEPS):
            items = data(rng, 8)
            for x in items[:3]:
                h.update(x.numpy().tobytes())
            h.update(bytes([items[3]]))
            scores, check = train_step(
                net, opt, items, label != "match", i in (0, 159, 319)
            )
            history.append(scores)
            if check:
                audit.append(check)
        elapsed = time.perf_counter() - t
        current = reload_model(net, dict(depth=0) if label == "local" else {})
        assert base == checksums[label][0] and h.hexdigest() == checksums[label][2]
        if mode == "mix":
            assert fingerprint(current) == checksums[label][1]
            mechanism.READ = "learned"
            assess(label + "_learned", current)
            mechanism.READ = mode
        assess(label, current)
        arrays[label + "_trace"] = np.array(history)
        records[label].update(
            init=base,
            final=fingerprint(net),
            exposure=h.hexdigest(),
            audit=audit,
            seconds=elapsed,
        )
        print(
            seed,
            label,
            records[label]["scores"],
            records[label]["relation"],
            flush=True,
        )
    for key in ("exposure", "init"):
        assert len(set(records[k][key] for k in ("match", "both", "local"))) == 1
    assert np.array_equal(arrays["both_trace"][0, :6], arrays["match_trace"][0, :6])
    checks = {}
    for label in ("both", "match", "local"):
        a = arrays[label + "_rel"]
        diff = {
            k: [interval(x - y) for x, y in zip(a, arrays[k + "_rel"], strict=True)]
            for k in ("match", "zero", "local", "signed", "pool")
        }
        lift = diff["zero"][0]
        preserve = diff["zero"][1]
        test = dict(
            gain=lift[0] >= 0.02 and lift[1] > 0,
            relation=a[0].mean() >= 0.60,
            oracle=preserve[0] >= -0.015 and a[1].mean() >= 0.60,
            transfer=arrays[label].mean(1).min() >= 0.50
            and arrays[label].mean() >= 0.75,
        )
        checks[label] = dict(
            changes=diff,
            flags={k: bool(x) for k, x in test.items()},
            eligible=all(test.values()),
        )
    f = d / f"{mode}-{seed}.npz"
    np.savez_compressed(f, **arrays)
    return dict(
        seed=seed,
        raw_sha256=sha(f),
        records=records,
        checks=checks,
        reference={
            k: arrays[k].mean(1).tolist()
            for k in ["signed_rel", "pool_rel", "fixed", "raw", "same"]
        },
    )


def paired(seed, d):
    return {k: trial(seed, d, k) for k in ("mix", "learned")}


def main():
    digest = ready()
    d = ROOT / "runs/screen"
    d.mkdir(parents=True, exist_ok=False)
    mechanism.READ = "learned"
    smoke = full()
    print("full", smoke["params"], flush=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        jobs = [ex.submit(paired, i, d) for i in (52, 53)]
        result = [job.result() for job in jobs]
    eligible = {
        k: all(r["learned"]["checks"][k]["eligible"] for r in result)
        for k in ("match", "both", "local")
    }
    eligible["extra"] = eligible["both"] and all(
        r["learned"]["checks"]["both"]["changes"]["match"][0][0] >= 0.01
        and r["learned"]["checks"]["both"]["changes"]["match"][0][1] > 0
        for r in result
    )
    out = dict(
        release=digest, smoke=smoke, seeds=result, eligible=eligible, synthetic=True
    )
    (d / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(eligible)


if __name__ == "__main__":
    main()
