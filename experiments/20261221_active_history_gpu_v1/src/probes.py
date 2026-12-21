"""Read-only probes. No answer, annotated address, or threshold in model inputs."""

import numpy as np
import torch

from .data import batch, pack_grid
from .history import local, random_pool, scene, targets, swap_surroundings
from .learner import errors, questions, routes
from .ridge import apply, fit


@torch.no_grad()
def masked(m, q, spec, seed):
    x, _, _, seen = batch(q, spec)
    merged = []
    for sign in (1, -1):
        s = scene(m.models, x, seen, sign)
        choices = routes(m, s, sign, seed)
        ix = torch.stack(list(choices.values()), 2)
        loc = local(s, ix)
        keys = list(choices)
        scrambled = swap_surroundings(
            loc[:, :, keys.index("active")], loc[:, :, keys.index("matched_random")]
        )
        loc = torch.cat([loc, scrambled[:, :, None]], 2)
        keys.append("surroundings")
        output = m.reader(s.g, questions(s), loc)
        y = targets(x, seen, sign)
        mse = errors(output, y)
        # Extra candidate set and labels belong only to the post-choice diagnostic.
        pool = random_pool(s, 16, seed + 20000)
        candidates = local(s, pool)[:, None].expand(-1, 2, -1, -1)
        other = errors(m.reader(s.g, questions(s), candidates), y)
        best = torch.minimum(other.amin(-1), mse.amin(-1))
        ref = {key: mse[:, :, k] for k, key in enumerate(keys)}
        ref["oracle_subset"] = best
        ref["abstain"] = (choices["active"] < 0).float()
        ref["extreme_hit"] = (choices["active"] == choices["extreme"]).float()
        merged.append(torch.stack(list(ref.values()), -1))
    return list(ref), torch.stack(merged, 1).cpu().numpy()


@torch.no_grad()
def measure_mask(m, q, spec, limit=128):
    pieces = []
    for ix, sub in enumerate(spec.split(limit)):
        names, e = masked(m, q, sub, 3351 + ix)
        pieces.append(e)
    errors = np.concatenate(pieces)
    return names, errors.reshape(len(spec), 2, 2, 2, len(names)).mean(
        (1, 2), dtype="f8"
    )


def windows(p, table):
    i, t, j = table[:, :3].T
    return p.grid[i[:, None], j[:, None], t[:, None] + np.arange(512)]


@torch.no_grad()
def extract(m, p, table, side, wick=None, intervention=None):
    # Only indices in the first three columns are needed to materialize an input.
    acc = {}

    def put(name, v):
        acc.setdefault(name, []).append(v.cpu().numpy())

    for i in range(0, len(table), 256):
        part = table[i : i + 256]
        z = windows(p, part)
        span = 511
        if intervention is not None:
            ix = np.arange(len(part))
            at = part[:, 3]
            if intervention == "reverse":
                pos = at[:, None] + np.arange(1, 5)
                z[ix[:, None], pos] = z[ix[:, None], pos[:, ::-1]]
            else:
                assert intervention == "terminal"
                # Keep the earlier 511 identical. Mirror terminal displacement, preserving the last candle's shape.
                z[:, -1, :] += 2 * (z[:, 0, 0] - z[:, -1, 3])[:, None]
            # Verify that the intended answer actually flipped.
            check = z[ix[:, None], at[:, None] + np.arange(1, 5), 3]
            local_up = check[:, 2:].sum(1) > check[:, :2].sum(1)
            new = local_up == (z[:, -1, 3] > z[:, 0, 0])
            assert (new != np.isin(part[:, 4], [0, 3])).all()
        if wick is not None:
            span = wick
            # Altered versions are built independently of both the selector and answerer.
            ix = np.arange(len(part))
            at = part[:, 3]
            field = 1 if side == 1 else 2
            same = z.copy()
            j = 511 - span + (at - (511 - span) + span // 2) % span
            same[ix, j, field] = z[ix, at, field]
            cut = side * np.maximum(side * z[ix, at, 0], side * z[ix, at, 3])
            changed = z.copy()
            changed[ix, at, field] = cut
            repeat = same.copy()
            repeat[ix, at, field] = cut
            z = np.stack([z, changed, same, repeat], 1).reshape(-1, 512, 4)
            prior = (side * z[:, 511 - span : 511, field]).max(1)
            ends = side * z[:, 511, [field, 3]]
            answer = (ends <= prior[:, None]).sum(1)
            # Post-hoc reporting only. Never part of a query or input.
            acc.setdefault("touch", []).append((ends == prior[:, None]).any(1))
            assert np.array_equal(answer.reshape(-1, 4), part[:, [4, 5, 4, 4]])
        x = torch.as_tensor(pack_grid(z), device=m.device).float()
        s = scene(
            m.models, x, torch.ones_like(x[:, :, 0], dtype=torch.bool), side, span
        )
        choices = routes(m, s, side, 4273 + i)
        # Transfer uses the path query, no hidden interval and no label-dependent selection.
        put("G", s.g)
        put("F", s.f)
        put("Z", s.z)
        for name, index in choices.items():
            put(name, local(s, index[:, 0]))
            put(name + "_index", index[:, 0])
    return {k: np.concatenate(v) for k, v in acc.items()}


def address_view(v):
    # Nonlinear address-only + abstention control with the same 32 columns.
    x = v["active_index"]
    b = x[:, None] * np.arange(1, 16)[None, :] * np.pi / 512
    return np.column_stack([x / 511, x < 0, np.sin(b), np.cos(b)])


def inputs(v):
    pairs = {
        name: (v["G"], v[name])
        for name in (
            "none",
            "extreme",
            "fixed",
            "active",
            "untrained",
            "random",
            "replacement",
            "matched_random",
            "wrong_background",
        )
    }
    # Keep the chosen candle, zero its surrounding closes and neighboring summaries.
    isolated = v["active"].copy()
    isolated[:, :16] = 0
    isolated[:, 20:24] = 0
    pairs["center_only"] = (v["G"], isolated)
    disturbed = v["active"].copy()
    disturbed[:, :16] = v["matched_random"][:, :16]
    disturbed[:, 20:24] = v["matched_random"][:, 20:24]
    pairs["surroundings"] = (v["G"], disturbed)
    for tag, ctx, strategy in (("fixed", "F", "fixed"), ("initial", "Z", "untrained")):
        for route in ("none", "extreme", "random", strategy):
            pairs[tag + "_" + route] = (v[ctx], v[route])
    pairs["address"] = (v["G"], address_view(v))
    pairs["fixed_shared"] = (v["F"], v["active"])
    pairs["initial_shared"] = (v["Z"], v["active"])
    pairs["active_additive"] = (v["G"], v["active"])
    return pairs


def mapped(a, b, name, stats):
    g = (a - stats[0]) / stats[1]
    neighborhood = (b - stats[2]) / stats[3]
    if name == "active_additive":
        # 512 within-background + 512 within-local products, no cross terms.
        i, j = np.triu_indices(32)
        more = np.hstack(
            [
                g[:, i[:512]] * g[:, j[:512]],
                neighborhood[:, i[:512]] * neighborhood[:, j[:512]],
            ]
        )
    else:
        more = (g[:, :, None] * neighborhood[:, None, :]).reshape(len(g), -1)
    return np.hstack([g, neighborhood, more])


def transfer(cal, y, dev):
    preds, coef = {}, {}
    bank = inputs(dev)
    for name, (a, b) in inputs(cal).items():
        stats = np.stack(
            [a.mean(0), a.std(0).clip(0.001), b.mean(0), b.std(0).clip(0.001)]
        ).astype("f8")
        w = fit(mapped(a, b, name, stats), y, 2)
        u, v = bank[name]
        pred = np.concatenate(
            [
                apply(mapped(u[i : i + 512], v[i : i + 512], name, stats), w).argmax(1)
                for i in range(0, len(u), 512)
            ]
        )
        preds[name] = pred
        coef[name] = np.vstack([stats.ravel().reshape(-1, 2), w])
    return preds, coef


def wick_scores(cal, fit_rows, dev, rows):
    yc = fit_rows[:, [4, 5, 4, 4]].flatten()
    y = rows[:, [4, 5, 4, 4]]
    ret = {}
    touch = dev["touch"].reshape(-1, 4)
    raw = dict(touch=touch)
    bank_cal, bank_dev = inputs(cal), inputs(dev)
    for name in (
        "none",
        "extreme",
        "fixed",
        "active",
        "untrained",
        "address",
        "replacement",
    ):
        x = np.hstack(bank_cal[name])
        z = np.hstack(bank_dev[name])
        w = fit(x, yc, 3)
        pred = apply(z, w).argmax(1).reshape(-1, 4)
        raw[name] = pred
        raw[name + "_coef"] = w
        h = pred == y
        by_case = {}
        for label, subset in (
            ("touch", touch[:, :2].any(1)),
            ("strict", ~touch[:, :2].any(1)),
            ("strict_below", (y[:, 0] == 2) & ~touch[:, 0]),
        ):
            by_case[label] = dict(
                n=int(subset.sum()),
                both=float(h[subset, :2].all(1).mean()) if subset.any() else None,
            )
        ret[name] = dict(
            by_case=by_case,
            both=float(h[:, :2].all(1).mean()),
            stable=float(h[:, 2:].all(1).mean()),
            false_flip=float((pred[:, 2] != pred[:, 3]).mean()),
        )
    return ret, raw
