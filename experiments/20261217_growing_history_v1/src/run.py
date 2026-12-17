"""CPU synthetic comparison only. No real history or checkpoint input."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import multiprocessing as mp
from time import perf_counter
import numpy as np
import torch

from .binding import verify, ROOT, BIG, sha
from .targets import sample, Tasks, WEIGHTS, views
from .probes import observations, examine, reference, compare, stats
from .memory import MODES

BASE = ROOT / "runs/screen"
STEPS = 512
SEEDS = (62, 63)


def ready(n):
    torch.set_num_threads(n)
    torch.use_deterministic_algorithms(True)
    if np.__version__ != "2.3.3" or torch.__version__.split("+")[0] != "2.8.0":
        raise ValueError("versions")
    return verify()


def fingerprint(net):
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def step(net, opt, items, mode, audit):
    opt.zero_grad(set_to_none=True)
    losses = net(items, mode)
    weights = losses.new_tensor(WEIGHTS)
    total = losses @ weights
    if not torch.isfinite(total):
        raise ValueError("loss")
    result = {}
    if audit:
        layers = [b.pair.weight for b in net.encoder.layers]
        grad = [torch.autograd.grad(v, layers, retain_graph=True) for v in losses]
        norms = torch.stack([torch.stack([a.norm() for a in g]) for g in grad])
        if (
            (norms[:-1] <= 0).any()
            or (norms[-1] != 0).any()
            or not torch.isfinite(norms).all()
        ):
            raise ArithmeticError("disconnected")
        # Gram on the nine learned merge matrices.
        gram = sum(
            m @ m.T
            for m in [
                torch.stack([x.flatten() for x in col])
                for col in zip(*grad, strict=True)
            ]
        )
        norm = norms.norm(dim=-1).clamp_min(1.0e-14)
        result = dict(
            nine_norms=norms.tolist(),
            weighted_norms=(norm * weights).tolist(),
            cosine=(gram / norm[:, None] / norm[None, :]).tolist(),
            raw=losses.detach().tolist(),
        )
    total.backward()
    n = torch.nn.utils.clip_grad_norm_(
        [p for name, p in net.named_parameters() if not name.startswith("amplitude.")],
        1.0,
        error_if_nonfinite=True,
    )
    torch.nn.utils.clip_grad_norm_(
        net.amplitude.parameters(), 1.0, error_if_nonfinite=True
    )
    if audit:
        read = [float(p.grad.norm()) for p in net.encoder.read.parameters()]
        if min(read) <= 0:
            raise ValueError("read")
        result.update(read=read, grad=float(n))
    opt.step()
    return losses.detach().tolist(), result


def replay(net, opt, mode, items, cfg):
    buf = io.BytesIO()
    torch.save((net.state_dict(), opt.state_dict()), buf)
    buf.seek(0)
    state, adam = torch.load(buf, map_location="cpu", weights_only=True)
    copy = Tasks(**cfg)
    copy.load_state_dict(state, strict=True)
    newopt = torch.optim.AdamW(copy.parameters())
    newopt.load_state_dict(adam)
    new = newopt.state_dict()
    if new["param_groups"] != opt.state_dict()["param_groups"]:
        raise ValueError("optimizer configuration")
    for k, s in opt.state_dict()["state"].items():
        for t, x in s.items():
            assert torch.equal(x, new["state"][k][t])
    with torch.no_grad():
        _, x, _, _ = views(items, mode)
        args = (x, mode, mode in ("left", "narrow"))
        z = net.encode(*args)
        y = copy.encode(*args)
        if (
            not torch.equal(z, y)
            or not torch.equal(net.decode(z, mode), copy.decode(y, mode))
            or not torch.equal(net(items, mode), copy(items, mode))
        ):
            raise ValueError("state replay")
        return dict(nbytes=buf.getbuffer().nbytes, code=list(z.shape), restored=True)


def witness():
    n = 512
    j = np.arange(n - 1)[:, None]
    q = np.arange(n)[None, :]
    goal = np.diff(np.eye(n), axis=0) * (-1)

    def kernel(d):
        return np.maximum(1 - abs(d), 0)

    # Two scalar coordinates: address and signed amplitude.
    amps = np.linspace(0.2, 2, n - 1)[:, None] * np.where(j % 2, 1, -1)
    prediction = amps * (kernel(q - j) - kernel(q - j - 1))
    error = float(np.max(abs(prediction - amps * goal)))
    spectrum = np.linalg.svd(goal, compute_uv=False) ** 2
    assert error == 0 and len(spectrum) == 511 and min(spectrum) > 0
    return dict(
        rank=511,
        error=error,
        relative_SSE_lower={
            str(k): float(spectrum[k:].sum() / spectrum.sum())
            for k in (24, 48, 96, 512)
        },
    )


def worker(job):
    seed, mode = job
    seal = ready(2)
    torch.manual_seed(seed)
    cfg = dict(d=96, heads=6)
    net = Tasks(**cfg)
    init = fingerprint(net)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    data = hashlib.sha256()
    shown = hashlib.sha256()
    rng = np.random.default_rng(1976 + seed)
    audits = []
    lengths = []
    trace = []
    start = perf_counter()
    for i in range(1, STEPS + 1):
        items = sample(rng, 6, i)
        for u in items[:-1]:
            data.update(u.numpy().tobytes())
        data.update(str(items[-1]).encode())
        actual = views(items, mode)
        lengths.append(actual[1].size(1))
        for u in actual:
            shown.update(u.numpy().tobytes())
        raw, audit = step(net, opt, items, mode, i in (1, STEPS))
        trace.append(raw)
        if audit:
            audits.append(audit)
        if i % 128 == 0:
            print(seed, mode, i, np.mean(trace[-64:], 0).round(3), flush=True)
    restored = replay(net, opt, mode, items, cfg)
    cal = observations(119584, 1152)
    x = observations(119585, 384)
    native = "left" if mode == "narrow" else mode
    table = {}
    for k, layout in [("native", native), ("rolling", "fixed")]:
        if k == "rolling" and mode == "fixed":
            r = {
                u[len("native_") :]: a
                for u, a in table.items()
                if u.startswith("native_")
            }
        else:
            r = examine(net, mode, layout, cal, x, mode == "left")
        for key, a in r.items():
            if not np.isfinite(a).all():
                raise ArithmeticError(key)
            table[k + "_" + key] = a
    f = BASE / f"{mode}-{seed}.npz"
    np.savez_compressed(f, **table, trace=trace, lengths=lengths)
    print(seed, mode, stats(reference(x), table, "native_live_direct"), flush=True)
    return dict(
        seed=seed,
        mode=mode,
        init=init,
        release=seal,
        trained=fingerprint(net),
        params=sum(p.numel() for p in net.parameters()),
        time=perf_counter() - start,
        restored=restored,
        source=data.hexdigest(),
        views=shown.hexdigest(),
        exposure=int(sum(lengths) * 6),
        audit=audits,
        output=f.name,
        sha=sha(f),
    )


def collect(rows, ref):
    d = {}
    for seed in SEEDS:
        subset = {r["mode"]: r for r in rows if r["seed"] == seed}
        assert set(subset) == set(MODES)
        for k in ("source", "init", "params", "release"):
            if len({r[k] for r in subset.values()}) != 1:
                raise ValueError(k)
        assert len({subset[k]["views"] for k in ("left", "right", "narrow")}) == 1
        tables = {k: dict(np.load(BASE / r["output"])) for k, r in subset.items()}
        d[str(seed)] = compare(tables, ref)
    return d


def main():
    seal = ready(4)
    BASE.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(851)
    net = Tasks(**BIG)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    items = (*sample(np.random.default_rng(65437), 2, 1)[:-1], 448)
    _, audit = step(net, opt, items, "left", True)
    full = dict(
        params=sum(p.numel() for p in net.parameters()),
        audit=audit,
        restore=replay(net, opt, "left", items, BIG),
    )
    print("large synthetic check", full["params"], full["restore"], flush=True)
    del net, opt
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(worker, [(k, m) for k in SEEDS for m in MODES]))
    ref = reference(observations(119585, 384))
    f = BASE / "truth.npz"
    np.savez_compressed(f, **ref)
    report = dict(
        release=seal,
        full=full,
        witness=witness(),
        trials=rows,
        truth=sha(f),
        fixed={k: stats(ref, ref, k) for k in ("fixed", "left", "right")},
        comparisons=collect(rows, ref),
    )
    (BASE / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("complete", flush=True)


if __name__ == "__main__":
    main()
