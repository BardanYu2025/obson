from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing as mp
import json
import numpy as np
import torch
from .model import Learner
from .stream import data
from .assess import fresh, interval, reload, score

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


def white(c):
    x = c.reshape(-1, 16).astype(np.float64)
    cov = x.T @ x / len(x)
    vals, axes = np.linalg.eigh(cov)
    weights = 1 / np.sqrt(vals + 0.01 * vals.mean())
    return (axes * weights) @ axes.T, dict(
        top=float(vals[-1] / vals.sum()), rank=float(vals.sum() ** 2 / (vals @ vals))
    )


@torch.no_grad()
def measure(net, bank, support, arrays, label):
    def code(x):
        return torch.cat([reload(net.encode(t)) for t in x.split(24)]).double().numpy()

    w, summary = white(code(support))
    before = []
    after = []
    for x, y in bank.values():
        a = code(torch.from_numpy(x.reshape(-1, 512, 4)))
        before.append(score(a.reshape(len(a), -1), y))
        after.append(score((a @ w).reshape(len(a), -1), y))
    first = np.stack(before)
    second = np.stack(after)
    arrays[label] = first
    arrays[label + "_white"] = second
    summary.update(
        raw=first.mean(1).tolist(),
        white=second.mean(1).tolist(),
        change=interval(second[2] - first[2]),
    )
    return summary


def work(seed, folder):
    ready()
    bank = fresh(256)
    support = data(np.random.default_rng(6183827), 256)[1]
    pairs = json.loads((ROOT / "configs/replay.json").read_text())[str(seed)]
    arrays = {}
    out = {}
    for label, on in [("blocked", False), ("joint", True)]:
        torch.manual_seed(seed)
        net = Learner()
        start = fingerprint(net)
        if not on:
            out["initial"] = measure(net.state, bank, support, arrays, "initial")
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.0013, weight_decay=0.01, foreach=False
        )
        rng = np.random.default_rng(571217)
        h = hashlib.sha256()
        for i in range(320):
            items = data(rng, 6)
            for x in items[:2]:
                h.update(x.numpy().tobytes())
            h.update(bytes([items[2]]))
            train_step(net, opt, items, on, i in (0, 159, 319))
        if [start, fingerprint(net), h.hexdigest()] != pairs[label]:
            raise ValueError("replay mismatch")
        out[label] = measure(net.state, bank, support, arrays, label)
        print(seed, label, out[label], flush=True)
    f = folder / f"seed-{seed}.npz"
    np.savez_compressed(f, **arrays)
    return dict(seed=seed, summary=out, raw_sha256=sha(f), restored=True)


def main():
    digest = ready()
    d = ROOT / "runs/screen"
    d.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        jobs = [ex.submit(work, i, d) for i in (50, 51)]
        results = [job.result() for job in jobs]
    out = dict(release=digest, seeds=results, synthetic=True)
    (d / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
