"""One bounded artificial study. No real weights. Compare stored vectors and question-conditioned scores."""

import gc
import json
import sys
import time
import numpy as np
import torch
from checks import seal, ROOT, sha
from cases import D, TRAIN, TEST, stream, parent, bank, packet, query, read
from study import (
    basis,
    init,
    make_cache,
    order,
    fit,
    saved,
    restore,
    mix,
    digest,
)
from order import arms, fact, grade, crossed, describe, unit
from ceiling import challenge


def positive():
    # Both halves describe either an early trough followed by a late peak or its reverse.
    # Every half-closes up. The three extremal observations in each plateau are distinct from the ends.
    blocks = []
    for sign in [-1, 1]:
        m = np.rint(
            np.interp(np.arange(32), [0, 6, 22, 31], [0, sign * 20, -sign * 20, 1])
        )
        blocks.append(np.stack([m, m + 1, m - 1, m], 1))
    x = np.stack(
        [np.concatenate([blocks[i], blocks[j] + 1]) for i in range(2) for j in range(2)]
    )
    y = fact(x, 64)
    assert (y == [1, -1, -1, 1]).all()
    f, _ = arms(x, 64)
    assert (f["net"] == 1).all()
    v = f["nested"]
    out = np.prod(np.einsum("bhf,nhf->bnh", v, v), 2)
    assert (np.sign(out) == y[:, None] * y[None]).all()
    return True


def task_rows(x, n, key):
    f, code = arms(x, n)
    y = fact(x, n)
    idx = crossed(code, y, key)
    assert (
        idx.shape[1] == 4
        and (idx[:, :2] >= len(x) // 2).all()
        and (idx[:, 2:] < len(x) // 2).all()
    )
    return f, y, idx


def correlations(direction, z, teach, ix):
    left = ix[:, :2].reshape(-1)
    right = ix[:, 2:].reshape(-1)
    size = len(left) // 32 * 32
    out = []
    for i in range(0, size, 32):
        a, b = left[i : i + 32], right[i : i + 32]
        expected = (teach[a].transpose(1, 0, 2) @ teach[b].transpose(1, 2, 0)).prod(0)

        def centered(u):
            return unit(u - u.mean(1, keepdims=True))

        pred = direction[a] @ z[b].T
        out.extend((centered(pred) * centered(expected)).sum(1))
    return float(np.mean(out)) if out else None


def cosine(z):
    v = unit(z)
    return v, v


def direction(v):
    answer = mix(v.double())
    weak = answer.norm(dim=1) < 1e-6 * v.double().norm(dim=2).mean(1)
    answer[weak] = 0
    return answer.numpy(), int(weak.sum())


def add_records(f, ix, net, x, b, n, raw, crop, models, params, stored):
    ids = np.arange(len(x) // 2, len(x))
    # Query rows have no access to candidates or labels.
    records = f.setdefault("records", {})
    counts = {}
    directions = {k: [] for k in models}
    for i in range(0, len(ids), 128):
        j = ids[i : i + 128]
        v = query(net, x[j], b[j] if b is not None else None, n, crop, raw, True)
        for k, mats in models.items():
            value = v if mats is None else saved(v, params, mats)
            d, w = direction(value)
            directions[k].append(d)
            counts[k] = counts.get(k, 0) + w
    for k, parts in directions.items():
        mat = np.full((len(x), D), np.nan, dtype="f8")
        mat[ids] = np.concatenate(parts)
        records[k] = (mat, stored[k])
        records["cos_" + k] = cosine(stored[k])
    return counts


def price(net, x, rec, z, params, mats):
    y = read(net, rec)
    # Match byte storage and independent inverse. Reconstruct with no raw price input.
    disk = torch.from_numpy(
        np.frombuffer(
            torch.cat((rec[:, :3], z), 1).contiguous().numpy().tobytes(),
            dtype=np.float32,
        )
        .copy()
        .reshape(len(x), 4096)
    )
    recovered = restore(disk[:, 3:], params, mats)
    yr = read(net, torch.cat([disk[:, :3], recovered], 1))
    rel = float(
        (
            (recovered - rec[:, 3:]).norm(dim=-1)
            / rec[:, 3:].norm(dim=-1).clamp_min(1.0e-12)
        ).max()
    )

    def joint(v):
        return (v - x).abs().amax(-1) < 0.5

    def turns(a):
        diff = a[..., 3].round().diff(dim=1)
        return (diff[:, :-1] * diff[:, 1:] < 0).int() * diff[:, :-1].sign()

    changes = int((turns(yr) != turns(y)).sum())
    drift = float((yr - y).abs().max())
    orig = float(joint(y).double().mean())
    shifted = float(joint(yr).double().mean())
    add = float((joint(y) & ~joint(yr)).double().mean())
    return dict(
        relative=rel,
        max_drift=drift,
        joint=orig,
        post=shifted,
        turn_changes=changes,
        added=add,
        passed=rel < 1e-5
        and drift < 0.01
        and add <= 0.0002
        and changes / (len(x) * 510) <= 0.001,
    )


def held(net, seed, kind, params, rawparams, models):
    key = 1788123 + seed * 10 + int(kind == "shock")
    x = stream(4096, key, kind)
    t = np.arange(len(x) // 3 * 3).reshape(-1, 3)
    control = challenge(x.numpy().astype(float), t)
    b = bank(net, x)
    rec = packet(x, b[:, :, 0])
    raw = packet(x, None, True)
    stored = {"native": rec[:, 3:].double().numpy(), "raw": raw[:, 3:].double().numpy()}
    protection = {}
    for k, mats in models.items():
        israw = k in ["raw_joint", "raw_cosine"]
        z = saved((raw if israw else rec)[:, 3:], rawparams if israw else params, mats)
        stored[k] = z.double().numpy()
        if not israw:
            protection[k] = price(net, x[:128], rec[:128], z[:128], params, mats)
    rows = []
    for n in TRAIN + TEST:
        st = time.monotonic()
        f, y, idx = task_rows(x.numpy().astype(float), n, key + n)
        assert len(idx) > 0
        counts = {}
        for rawmode, crop, group in [
            (
                False,
                True,
                ["D", "residual", "cosine", "plain", "mismatch", "fixed", "native"],
            ),
            (True, True, ["raw", "raw_joint", "raw_cosine"]),
        ]:
            counts.update(
                add_records(
                    f,
                    idx,
                    net,
                    x,
                    b,
                    n,
                    rawmode,
                    crop,
                    {k: models.get(k) for k in group},
                    rawparams if rawmode else params,
                    stored,
                )
            )
        result = grade(f, y, idx)
        result["weak"] = counts
        result["span"] = n
        result["alignment"] = {}
        for k, (q, z) in f["records"].items():
            result["alignment"][k] = correlations(
                q, z, f["old" if k in ["A", "C"] else "nested"], idx
            )
        rows.append(result)
        del f
        print(
            seed,
            kind,
            n,
            "groups",
            len(idx),
            "elapsed",
            round(time.monotonic() - st, 1),
            flush=True,
        )
    outcomes = describe(rows[3:])
    s = outcomes["scores"]
    v = s["residual"]
    ok = dict(
        support=bool(outcomes["support"]),
        strong_positive=s["body_only"]["single"] >= 0.55
        and s["body_only"]["both"] > 0.25,
        single=v["single"] >= 0.55,
        both=v["both"] > 0.25,
        every=v["min_span"] > 0.5,
        protected=all(u["passed"] for u in protection.values()),
        over_controls=all(
            v["single"] >= s[k]["single"] + 0.02
            for k in (
                "plain",
                "mismatch",
                "fixed",
                "native",
                "raw_joint",
                "ramp",
                "cos_residual",
                "D",
                "continuous",
            )
        ),
    )
    diag = s["cos_cosine"]
    ok["protection_and_support"] = (
        bool(outcomes["support"]) and ok["strong_positive"] and ok["protected"]
    )
    direct = bool(
        ok["protection_and_support"]
        and diag["single"] >= 0.55
        and diag["min_span"] > 0.5
        and diag["both"] > 0.25
        and all(
            diag["single"] >= s[k]["single"] + 0.02
            for k in (
                "cos_native",
                "cos_fixed",
                "cos_D",
                "cos_raw_cosine",
                "cos_mismatch",
                "ramp",
                "continuous",
            )
        )
    )
    return dict(
        direct=direct,
        price=protection,
        by_span=rows,
        original=describe(rows[:3]),
        transfer=outcomes,
        limits=control,
        checks=ok,
        pass_all=all(ok.values()),
    )


def run(seed, folder):
    assert seed in (1811, 1812)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    root = ROOT / "runs" / str(seed)
    root.mkdir(exist_ok=False)
    data = dict(seed=seed, release=seal(), positive=positive(), groups={})
    net = parent(seed, folder)
    x = stream(6144, 934700 + seed, "walk")
    t = time.monotonic()
    ids = order(seed, len(x), 24)
    b = bank(net, x)
    print(seed, "prepared panel in", round(time.monotonic() - t, 2), flush=True)
    params = basis(packet(x, b[:, :, 0])[:, 3:], seed)
    rawparams = basis(packet(x, None, True)[:, 3:], seed)
    data["schedule"] = digest(ids)
    models = {"fixed": init(seed).requires_grad_(False).matrices()}
    torch.save((params, rawparams), root / "standard.pt")
    for crop, raw, modes in [
        (True, False, ["D", "residual", "plain", "mismatch", "cosine"]),
        (True, True, ["raw_joint", "raw_cosine"]),
    ]:
        cache = make_cache(net, x, b, rawparams if raw else params, crop, raw)
        print(seed, modes, "cached", round(time.monotonic() - t, 2), flush=True)
        trained, log = fit(cache, ids, modes, seed, root)
        models.update(trained)
        data["groups"][modes[0]] = log
        del cache
        gc.collect()
    assert len({v["initial"] for v in data["groups"].values()}) == 1
    expected = json.loads((ROOT / "configs/reference.json").read_text())[str(seed)]
    assert expected["schedule"] == data["schedule"]
    compare = data["groups"]["D"]["history"]["D"]
    delta = np.max(np.abs(np.array(compare)[:, :7] - np.array(expected["log"])[:, :7]))
    print("audit D drift", delta, flush=True)
    assert delta < 1e-7
    data["reference_drift"] = float(delta)
    data["assets"] = {p.name: sha(p) for p in root.glob("*.pt")}
    for kind in ["walk", "shock"]:
        with torch.no_grad():
            data[kind] = held(net, seed, kind, params, rawparams, models)
    data["elapsed"] = time.monotonic() - t
    with (root / "results.json").open("x") as file:
        json.dump(data, file, indent=2, allow_nan=False, default=lambda x: x.item())


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
