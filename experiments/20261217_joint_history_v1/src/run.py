"""CPU synthetic comparison only. No real history or checkpoint input."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import multiprocessing as mp
from time import perf_counter
import numpy as np
import torch

from .prove import verify, ROOT, BIG, sha, verify_joint
from .targets import samples, Tasks, WEIGHTS
from .evaluate import evaluate, dataset, refs, summary, ci

BASE = ROOT / "runs/screen"
STEPS = 512
SEEDS = (58, 59)
MODES = ("base", "joint")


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
            or ((norms[-1] == 0).any() if mode == "joint" else (norms[-1] != 0).any())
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


def restore(net, opt, x, mode, cfg):
    buf = io.BytesIO()
    torch.save((net.state_dict(), opt.state_dict()), buf)
    buf.seek(0)
    model, state = torch.load(buf, weights_only=True, map_location="cpu")
    rebuilt = Tasks(**cfg)
    rebuilt.load_state_dict(model, strict=True)
    optimizer = torch.optim.AdamW(rebuilt.parameters())
    optimizer.load_state_dict(state)
    if fingerprint(rebuilt) != fingerprint(net):
        raise ValueError("weights")
    for key, vals in opt.state_dict()["state"].items():
        for k, v in vals.items():
            if not torch.equal(v, optimizer.state_dict()["state"][key][k]):
                raise ValueError("adam")
    with torch.no_grad():
        u = net.encoder(x, "closed")
        v = rebuilt.encoder(x, "closed")
        if not torch.equal(u, v) or not torch.equal(net.decode(u), rebuilt.decode(v)):
            raise ValueError("state replay")
    return dict(
        bytes=buf.getbuffer().nbytes,
        code=list(u.shape),
        ohlc_fields=list(net.decode(u).shape),
        equal=True,
    )


def sizes(net):
    def count(m):
        return sum(p.numel() for p in m.parameters())

    e = net.encoder
    return dict(
        total=count(net),
        encoder=count(e),
        stem=count(e.stem) + count(e.sensor),
        time=count(e.layers),
        read=count(e.read),
        heads=count(net) - count(e),
    )


def smoke():
    torch.manual_seed(3492)
    net = Tasks(**BIG)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    items = samples(np.random.default_rng(55170), 2)
    _, audit = step(net, opt, items, "joint", True)
    return dict(
        sizes=sizes(net),
        audit=audit,
        restore=restore(net, opt, items[1], "joint", BIG),
    )


def trial(job):
    seed, mode = job
    seal = ready(2)
    torch.manual_seed(seed)
    net = Tasks()
    t0 = perf_counter()
    init = fingerprint(net)
    rng = np.random.default_rng(seed + 300000)
    h = hashlib.sha256()
    ev = dataset()
    cold = evaluate(net, "closed", ev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.01)
    trace = []
    audits = []
    for i in range(1, STEPS + 1):
        batch = samples(rng, 6)
        for x in batch:
            h.update(x.numpy().tobytes())
        row, audit = step(net, opt, batch, mode, i in (1, STEPS))
        trace.append(row)
        if audit:
            audits.append(audit)
        if i % 128 == 0:
            print(seed, mode, i, np.mean(trace[-64:], axis=0).round(3), flush=True)
    replay = restore(net, opt, batch[1], mode, {})
    post = evaluate(net, "closed", ev, True)
    f = BASE / f"{mode}-{seed}.npz"
    np.savez_compressed(
        f, **post, initial=cold["read"], initial_probe=cold["probe"], trace=trace
    )
    report = dict(
        seed=seed,
        mode=mode,
        release=seal,
        sizes=sizes(net),
        init=init,
        last=fingerprint(net),
        data=h.hexdigest(),
        cold=summary(cold),
        post=summary(post),
        audit=audits,
        seconds=perf_counter() - t0,
        output=f.name,
        sha256=sha(f),
        restore=replay,
    )
    print(seed, mode, report["post"], flush=True)
    return report


def comparisons(rows):
    out = {}
    for seed in SEEDS:
        trials = [r for r in rows if r["seed"] == seed]
        for k in ("init", "release", "data", "sizes"):
            assert len({str(r[k]) for r in trials}) == 1
        d = {r["mode"]: dict(np.load(BASE / r["output"])) for r in trials}
        assert set(d) == set(MODES)
        results = {}
        for key, a in d.items():

            def gap(ref):
                return ci((a["read"][:, :4] - ref[:, :4]).mean(1))

            results[key] = {
                t: gap(a[t])
                for t in ("initial", "wrong", "mismatch_q", "mismatch_raw", "root")
                if t in a
            }
            results[key]["probe_init"] = ci(
                (a["probe"][:, :4] - a["initial_probe"][:, :4]).mean(1)
            )
            for rival, b in d.items():
                if key != rival:
                    results[key][rival] = gap(b["read"])
                    for k in ["newwick", "newrepeat", "headwick", "headrepeat"]:
                        results[key][k] = ci(a[k] - b[k])
                    for i, k in enumerate(("order", "duration", "repetition", "wick")):
                        results[key][k] = ci(a["retrieval"][i] - b["retrieval"][i])
        out[str(seed)] = results
    return out


def main():
    seal = ready(4)
    BASE.mkdir(parents=True, exist_ok=False)
    big = smoke()
    print("full-size synthetic replay", big["sizes"], big["restore"], flush=True)
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(trial, [(seed, m) for seed in SEEDS for m in MODES]))
    base = refs(dataset())
    np.savez_compressed(BASE / "fixed.npz", **base)
    report = dict(
        release=seal,
        steps=STEPS,
        weights=WEIGHTS,
        large=big,
        joint=verify_joint(),
        rows=rows,
        paired=comparisons(rows),
        fixed=dict(
            probe=base["probe"].mean(0).tolist(),
            retrieval=base["retrieval"].mean(1).tolist(),
            sha256=sha(BASE / "fixed.npz"),
        ),
    )
    (BASE / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Complete", report["fixed"], flush=True)


if __name__ == "__main__":
    main()
