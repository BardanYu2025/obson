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
from .targets import samples, Tasks, WEIGHTS
from .screen import evaluate, sample, fixed, view, stats, compare, price_cost
from .memory import MODES

BASE = ROOT / "runs/screen"
STEPS = 512
SEEDS = (60, 61)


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
    if audit:
        result["edge_out"] = float(net.edge[-1].weight.grad.norm())
        assert (result["edge_out"] > 0) == (mode in ("edge", "both"))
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
        u = net.encode(x, mode)
        v = rebuilt.encode(x, mode)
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
        edge=count(net.edge),
        heads=count(net) - count(e) - count(net.edge),
    )


def smoke():
    torch.manual_seed(3492)
    net = Tasks(**BIG)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    items = samples(np.random.default_rng(55170), 2)
    _, audit = step(net, opt, items, "both", True)
    return dict(
        sizes=sizes(net),
        audit=audit,
        restore=restore(net, opt, items[1], "both", BIG),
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
    ev = sample()
    cold = evaluate(net, mode, ev, False)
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
    post = evaluate(net, mode, ev, True)
    f = BASE / f"{mode}-{seed}.npz"
    np.savez_compressed(
        f, **post, initial=cold["decision"], initial_read=cold["direct"], trace=trace
    )
    report = dict(
        seed=seed,
        mode=mode,
        release=seal,
        sizes=sizes(net),
        init=init,
        last=fingerprint(net),
        data=h.hexdigest(),
        cold=view(cold),
        post=view(post),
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
        for k in ("init", "release", "data", "sizes", "cold"):
            assert len({str(r[k]) for r in trials}) == 1
        files = {r["mode"]: dict(np.load(BASE / r["output"])) for r in trials}
        assert set(files) == set(MODES)
        for data in files.values():
            for k in ["initial", "truth", "initial_read", "conflict"]:
                np.testing.assert_array_equal(files["base"][k], data[k])
            for k in data:
                if not np.isfinite(data[k]).all():
                    raise ArithmeticError(k)
        out[str(seed)] = compare(files)
    return out


def rank_check():
    # Verify singular values and relative gradient magnitudes on identical synthetic activations, no updates.
    torch.manual_seed(56147)
    net = Tasks(**BIG)
    q, _ = torch.linalg.qr(torch.randn(512, 512, dtype=torch.double))
    q = q.float()
    rows = []
    rng = np.random.default_rng(57721)
    for trial_index in range(4):
        batch = samples(rng, 3)
        with torch.no_grad():
            old, x, twin, mask = batch
            shown = torch.ones_like(mask)
            original = net.encode(
                torch.cat([old, x, twin, x]),
                "base",
                torch.cat([shown, shown, shown, mask]),
            )
        grad = []
        row = {}
        for rank in (48, 512):
            a = original.detach().requires_grad_()
            z = (512 / rank) ** 0.5 * (a @ q[:, :rank])
            h = z @ q[:, :rank].T
            hh = z.detach().numpy()
            from_bytes = (
                torch.from_numpy(
                    np.frombuffer(hh.tobytes(), dtype=hh.dtype).reshape(hh.shape).copy()
                )
                @ q[:, :rank].T
            )
            torch.testing.assert_close(h.detach(), from_bytes, atol=1.0e-5, rtol=1.0e-5)
            terms = net.loss_from_states(batch, h, "base")
            loss = terms @ terms.new_tensor(WEIGHTS)
            g = torch.autograd.grad(loss, a)[0]
            grad.append(g)
            row[str(rank)] = dict(
                norm=float(z.detach().norm(dim=-1).mean()),
                loss=float(loss.detach()),
                upstream=float(g.norm()),
                terms=terms.detach().tolist(),
            )
        row["gradient_cos"] = float(
            torch.nn.functional.cosine_similarity(
                grad[0].flatten(), grad[1].flatten(), dim=0
            )
        )
        rows.append(row)
    return dict(q=hashlib.sha256(q.numpy().tobytes()).hexdigest(), rows=rows)


def main():
    seal = ready(4)
    BASE.mkdir(parents=True, exist_ok=False)
    cost = price_cost()
    big = smoke()
    print(
        "Synthetic only, reference full-width check",
        big["sizes"],
        big["restore"],
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(trial, [(seed, m) for seed in SEEDS for m in MODES]))
    ref = fixed(sample())
    np.savez_compressed(BASE / "fixed.npz", cost=cost, **ref)
    report = dict(
        release=seal,
        steps=STEPS,
        weights=WEIGHTS,
        large=big,
        ranks=rank_check(),
        rows=rows,
        paired=comparisons(rows),
        costs=cost[:, [0, 1, 31, 63, 127, 255, 256, 510]].tolist(),
        fixed=dict(
            price=stats(ref["y"], ref["price"]),
            probe=stats(ref["y"], ref["probe"]),
            fact=ref["fact"].mean(0).tolist(),
            sha256=sha(BASE / "fixed.npz"),
        ),
    )
    (BASE / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Complete", report["fixed"], flush=True)


if __name__ == "__main__":
    main()
