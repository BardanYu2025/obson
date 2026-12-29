"""Original decoder only. Edits are paired perturbations, not evidence of semantic necessity."""

import numpy as np
from .identity import CFG
from .trace import SIGNS, transfer
from .inference import batch, decode, encode_batch

EDITS = [
    "clean",
    "remove",
    "reinforce",
    "random",
    "null",
    "inject_minus",
    "inject_half",
    "inject_plus",
]
METRICS = [
    "finite",
    "valid",
    "cycle",
    "cycle_scale_relative",
    "cycle_anchor_bp",
    "grid_comparable",
    "grid_valid",
    "grid_cycle",
    "grid_cycle_scale_relative",
    "grid_cycle_anchor_bp",
    "joint_tick",
    "price_mae_bp",
    "early_bp",
    "late_bp",
    "gap_bp",
    "excess_bp",
    "spill_bp",
    "donor_bp",
    "outside_max_bp",
    "energy",
    "truth_turn_recall",
    "truth_false_rate",
]


def safe_decode(net, z):
    try:
        return decode(net, z)
    except FloatingPointError:
        if len(z) == 1:
            return np.full((1, 512, 4), np.nan)
        m = len(z) // 2
        return np.concatenate([safe_decode(net, part) for part in (z[:m], z[m:])])


def legality(y):
    return (
        np.isfinite(y).all((1, 2))
        & (y > 0).all((1, 2))
        & (y[:, :, 1] >= np.maximum(y[:, :, 0], y[:, :, 3])).all(1)
        & (y[:, :, 2] <= np.minimum(y[:, :, 0], y[:, :, 3])).all(1)
    )


def cycle(net, z, y, valid):
    drift = np.full(len(z), np.nan)
    ds = drift.copy()
    da = drift.copy()
    if valid.any():
        state = encode_batch(net, y[valid]).astype("f8")
        assert np.array_equal(state[:, 0], z[valid, 0])
        other = state[:, 3:]
        ds[valid] = np.abs(state[:, 2] / z[valid, 2] - 1)
        da[valid] = 1e4 * np.abs(np.log(state[:, 1] / z[valid, 1]))
        c = z[valid, 3:].astype("f8")
        drift[valid] = np.linalg.norm(other - c, axis=1) / np.maximum(
            np.linalg.norm(c, axis=1), 1.0e-12
        )
    return drift, ds, da


def turns(p):
    r = np.diff(p, axis=1)
    return (r[:, 1:] * r[:, :-1] < 0) * np.sign(r[:, :-1])


def measures(net, z, y, truth, ticks, sites, n, side, power):
    finite = np.isfinite(y).all((1, 2)) & (y > 0).all((1, 2))
    raw = legality(y)
    loop = cycle(net, z, y, raw)
    can = (ticks > 0) & finite
    grid = np.where(can, ticks, 1)[:, None, None]
    rounded = np.rint(y / grid) * grid
    valid = can & legality(rounded)
    extra = cycle(net, z, rounded, valid)
    joint = ((np.abs(rounded - truth) < 0.5 * grid).all(2)).mean(1)
    # A broken tick-level candle is a miss even if other prices are right.
    joint = np.where(can, joint, np.nan)
    a, b = (
        turns(np.rint(truth[:, :, 3] / grid[:, :, 0])),
        turns(np.rint(y[:, :, 3] / grid[:, :, 0])),
    )
    correct = ((a == b) & (a != 0)).sum(1)
    count = (a != 0).sum(1)
    recall = np.where(can & (count > 0), correct / np.maximum(count, 1), np.nan)
    false = np.where(
        can & ((a == 0).sum(1) > 0),
        ((a == 0) & (b != 0)).sum(1) / np.maximum((a == 0).sum(1), 1),
        np.nan,
    )
    e = 1e4 * np.log(y / truth)
    r = np.arange(len(z))
    channel = 1 if side == 1 else 2
    early = side * e[r, sites[:, 0], channel]
    late = side * e[r, sites[:, 2], channel]

    def relative_extreme(q):
        v = side * np.log(q[:, :, channel])
        k = 512 - n // 2
        return v[:, -8:].max(1) - v[:, k - 8 : k].max(1)

    margin = 1e4 * (relative_extreme(y) - relative_extreme(truth))
    donor = np.abs(e[r[:, None], sites[:, [1, 3]], channel]).mean(1)
    rest = np.abs(e)
    rest[r[:, None], sites, channel] = 0
    return np.stack(
        [
            finite,
            raw,
            *loop,
            can,
            valid,
            *extra,
            joint,
            np.abs(e).mean((1, 2)),
            early,
            late,
            margin,
            1e4
            * (
                np.maximum(0, relative_extreme(y))
                - np.maximum(0, relative_extreme(truth))
            ),
            rest.sum((1, 2)) / (2048 - 4),
            donor,
            rest.max((1, 2)),
            power,
            recall,
            false,
        ],
        1,
    )


def edits(records, direction, placebo, rng):
    # For corner 00 or 11 subtract the mixed difference, for 01 or 10 add it.
    c = records[:, :, 3:].astype("f8")
    delta = (c[:, 3] - c[:, 2]) - (c[:, 1] - c[:, 0])
    energy = np.linalg.norm(delta, axis=1)

    def equal(v):
        return (
            v
            * energy[:, None]
            / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-30)
        )

    noise = equal(rng.normal(size=delta.shape))
    injection = equal(direction)
    null = equal(placebo)
    options = [
        np.zeros_like(c),
        -SIGNS[None, :, None] * delta[:, None],
        SIGNS[None, :, None] * delta[:, None],
    ]
    # All four corners get the same independent dose. No answer selects a sign.
    options.extend(
        np.broadcast_to(x[:, None], c.shape)
        for x in (noise, null, -injection, 0.5 * injection, injection)
    )
    for v in options:
        z = records.copy()
        z[:, :, 3:] = (c + v).astype("f4")
        assert np.array_equal(z[:, :, :3], records[:, :, :3])
        yield z, np.linalg.norm(z[:, :, 3:].astype("f8") - c, axis=2)


def intervene(net, tape, pair, records, ref, donor_product, probe=False):
    rng = np.random.default_rng(CFG["seed"] + pair.span + pair.side)
    m = pair.count
    j = rng.permutation(m)[: 2 if probe else CFG["intervention_pairs"]]
    ix = np.r_[j, j + m]
    record = records[ix]
    truth = pair.inputs(tape, ix).transpose(1, 0, 2, 3).reshape(-1, 512, 4)
    tick = np.repeat(pair.tick[ix], 4)
    loc = np.repeat(pair.loc[ix], 4, axis=0)
    directions = [
        transfer(ref[k], donor_product, pair.product[ix]) for k in ("joint", "placebo")
    ]
    lengths = np.stack([np.linalg.norm(v, axis=1) for v in directions], axis=1)
    output = []
    for z, power in edits(record, *directions, rng):
        z = z.reshape(-1, 4096)
        results = []
        for b in batch(len(z)):
            y = safe_decode(net, z[b])
            results.append(
                measures(
                    net,
                    z[b],
                    y,
                    truth[b],
                    tick[b],
                    loc[b],
                    pair.span,
                    pair.side,
                    power.reshape(-1)[b],
                )
            )
        output.append(np.concatenate(results).reshape(len(ix), 4, -1))
    values = np.stack(output, axis=1)
    if not (values[:, 0, :, 0] == 1).all():
        raise FloatingPointError("invalid clean output")
    return dict(edit_indices=ix, edit_reference_norm=lengths, effects=values)
