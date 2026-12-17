"""The only bridge to either probe is a byte roundtrip of the retained coordinates."""

import numpy as np
import torch
from .identity import CFG
from .questions import (
    fields,
    rv,
    PHASE,
    OBS,
    TURN,
    synthetic,
    event,
    direction,
    contrast,
)
from .panel import quote


def stored(x):
    a = np.asarray(x, dtype="<f4", order="C")
    if not np.isfinite(a).all():
        raise FloatingPointError("non-finite state or readout")
    return np.frombuffer(a.tobytes(), dtype="<f4").reshape(a.shape)


def ridge(z, y):
    a = z.astype("f8")
    mu = a.mean(0)
    sd = a.std(0).clip(1.0e-6)
    a = (a - mu) / sd
    w = np.linalg.solve(
        a.T @ a + len(a) * CFG["ridge"] * np.eye(a.shape[-1]), a.T @ (y - y.mean(0))
    )
    w /= sd[:, None]
    return w, y.mean(0) - mu @ w


def pca(z, n):
    mu = z.mean(0, dtype="f8")
    x = z - mu
    v = np.linalg.eigh(x.T @ x)[1][:, -n:]
    return mu, v


def thin(z, basis):
    mu, v = basis
    return stored((z - mu) @ v)


@torch.no_grad()
def encode(model, basis, x, stream=False):
    t = torch.as_tensor(x, dtype=torch.float32, device=basis.device)
    with torch.no_grad():
        return stored(model.encode(t, basis, stream=stream).cpu().numpy())


def calibrated(net, basis, x, also_compress):
    """Combine fixed linear maps once in double precision. No label fitting for direct."""
    z = np.concatenate([encode(net, basis, w) for w in pieces(x)])
    target = np.concatenate(rv(x), 1)
    u = basis.detach().cpu().numpy().astype("f8")
    head = net.own.weight.detach().cpu().numpy().astype("f8").T
    bias = net.own.bias.detach().cpu().numpy().astype("f8")
    w = u.T @ head
    specs = {"live": dict(direct=(w, bias), ridge=ridge(z, target))}
    if also_compress:
        mu, v = pca(z, CFG["compact"])
        specs["pca"] = dict(
            basis=(mu, v),
            direct=(v.T @ w, bias + mu @ w),
            ridge=ridge(thin(z, (mu, v)), target),
        )
    return specs


def pieces(x):
    n = CFG["evaluation_batch"]
    for start in range(0, len(x), n):
        yield x[start : start + n]


def price_error(z, spec, x, scale):
    # Log level relative to first open. Penalize an incorrect first gap and invalid wicks separately.
    r, g, u, lower = (
        (z @ spec["direct"][0] + spec["direct"][1])
        .reshape(len(z), 512, 4)
        .transpose(2, 0, 1)
    )

    def levels(change, gap, upper, lower):
        c = change.cumsum(1)
        o = c - change + gap
        return np.stack([o, np.maximum(o, c) + upper, np.minimum(o, c) - lower, c], -1)

    goal = levels(x[:, :, 0] + x[:, :, 1], x[:, :, 0], x[:, :, 2], x[:, :, 3])
    diff = abs(levels(r, g, u, lower) - goal) * scale[:, None, None]
    return np.column_stack(
        (
            diff.mean(1),
            diff.reshape(len(x), 4, 128, 4).mean((2, 3)),
            ((u < 0) | (lower < 0)).mean(1),
            abs(g[:, 0]) * scale,
        )
    )


def read(z, name, spec):
    w, b = spec[name]
    y = z @ w + b
    if name == "direct":
        r, g, u, lower = y.reshape(len(z), 512, 4).transpose(2, 0, 1)
        return r, abs(r - g) + u + lower
    return np.split(y, 2, axis=-1)


def uv(z, spec, name, ix):
    """Evaluate just the requested consecutive changes, never the encoder's intermediate rows."""
    w, b = spec[name]
    if name == "direct":
        w, b = w[:, ::4], b[::4]
    else:
        w, b = w[:, :512], b[:512]
    k = ix[..., None] + np.arange(2)
    if ix.min() < 1 or ix.max() > 510:
        raise ValueError("turn needs both neighbours")
    if ix.ndim == 2:
        # common positions [time, question] for a batch of natural markets
        return np.einsum("ntd,tkjd->ntkj", z, w.T[k]) + b[k]
    return np.einsum("ntd,ntkjd->ntkj", z, w.T[k]) + b[k]


def dct(n):
    a = np.cos(np.pi * (np.arange(512) + 0.5)[:, None] * np.arange(n) / 512) / 16
    a[:, 0] /= 2**0.5
    return a


def fixed_maps():
    return {
        f"{name}{n}": dct(n if name == "close" else n // 2)
        for n in (CFG["compact"], CFG["width"])
        for name in ("mix", "close")
    }


def project(x, q):
    if q.shape[1] == 512:
        return stored(x).astype("f8")
    return stored(x @ q) @ q.T


def pair_inputs(x):
    # [parent, side, 576, 4]. Remove the incoming gap of each new start.
    a = x[:, :, OBS[:, None] + np.arange(512), :].copy()
    a[:, :, :, 0, 0] = 0
    return a.reshape(-1, 512, 4)


def pair_question(p, bars, rows):
    x = np.stack([fields(bars, p, rows, j, 576, 0) for j in (0, 1)], axis=1)
    return x


def pair_ix(where):
    return np.repeat(where, 2)[:, None, None] - OBS[None, :, None]


def real_turns(bars, rows):
    x = bars["x"][rows[:, 0, None, None] + TURN[None, :, None] + np.arange(-1, 2), 3]
    return event(np.diff(x, axis=-1))


def questions(bars, p):
    arrays = {}
    for side, rows in [(0, p["single"]), (0, p["opposite"]), (1, p["opposite"])]:
        # Compare truth in unscaled log bp to keep price ties independent of training scales.
        q = quote(bars, rows[:, side] + 1, 512)
        close = q[:, :, 3]
        sign = np.sign(close[:, 31:] - close[:, :-31]).astype("i1")
        if rows is p["single"]:
            arrays["far"] = sign[:, :225]
            arrays["profile"] = contrast(1.0e4 * np.log(q[:, :, 1] / q[:, :, 2]))
            arrays["activity"] = np.log(q[:, :, 1] / q[:, :, 2]).mean(1)
        elif side == 0:
            other = sign
        else:
            arrays["opposed"] = np.where(sign * other < 0, other, 0)
            arrays["opposite_ties"] = (sign * other == 0).sum(1)
    arrays["turn"] = real_turns(bars, p["turn"])
    arrays["pair"] = p["labels"]
    arrays["pulse"] = synthetic()[2]
    return arrays


def new_answers():
    return {
        k: [] for k in ("far", "profile", "first", "second", "turn", "pair", "pulse")
    }


def add_price(out, mode, r, v):
    if mode == "single":
        out["far"].append(direction(r)[:, :225])
        if v is not None:
            out["profile"].append(contrast(v))
    else:
        out[mode].append(direction(r))


def join(answer):
    return {k: np.concatenate(a) for k, a in answer.items() if a}


def inputs(bars, p):
    n = CFG["evaluation_batch"]
    for key, side in [("single", 0), ("first", 0), ("second", 1)]:
        for w in pieces(p["single" if key == "single" else "opposite"]):
            yield key, fields(bars, p, w, side), None
    for w in pieces(p["turn"]):
        yield "turn", fields(bars, p, w, 0, 575, 0), PHASE
    for key in ("pair", "pulse"):
        if key == "pulse":
            x, pos, _ = synthetic()
        else:
            pos = p["where"]
        for i in range(0, len(pos), n):
            xx = (
                x[i : i + n]
                if key == "pulse"
                else pair_question(p, bars, p["pairs"][i : i + n])
            )
            yield key, pair_inputs(xx), pair_ix(pos[i : i + n])


def fixed(bars, p):
    mats = fixed_maps()
    result = {k: new_answers() for k in mats}
    for key, x, ix in inputs(bars, p):
        r, v = rv(x)
        if key == "turn":
            r = np.lib.stride_tricks.sliding_window_view(r, 512, axis=1).copy()
            r[:, :, 0] = x[:, :64, 1]
        for label, q in mats.items():
            out = result[label]
            if ix is None:
                add_price(
                    out,
                    key,
                    project(r, q),
                    project(v, q)
                    if label.startswith("mix") and key == "single"
                    else None,
                )
                continue
            if key != "turn":
                rs = project(r, q).reshape(-1, len(OBS), 512)
                y = np.take_along_axis(rs, ix + np.arange(2), axis=2).reshape(
                    -1, 2, len(OBS), 2
                )
            elif q.shape[1] == 512:
                y = stored(r)[
                    :, np.arange(64)[:, None, None], ix[..., None] + np.arange(2)
                ]
            else:
                z = stored(r @ q)
                y = np.einsum("ntd,tkjd->ntkj", z, q[ix[..., None] + np.arange(2)])
            out[key].append(stored(y))
    return {k: join(v) for k, v in result.items()}


def score_model(net, basis, also_compress, bars, p, progress=None):
    cal = np.concatenate([fields(bars, p, w) for w in pieces(p["calibration"])])
    specs = calibrated(net, basis, cal, also_compress)
    result = {k + "_" + j: new_answers() for k in specs for j in ("direct", "ridge")}
    extra = {}
    for tag, spec in specs.items():
        for head, (w, b) in spec.items():
            if head == "basis":
                extra["pca_mean"] = w
                extra["pca_columns"] = b
                continue
            extra[tag + "_" + head + "_matrix"] = w
            extra[tag + "_" + head + "_offset"] = b
    prev = None
    start = 0
    for key, x, ix in inputs(bars, p):
        if key != prev and progress:
            progress(key)
        prev = key
        live = np.concatenate(
            [encode(net, basis, chunk, stream=key == "turn") for chunk in pieces(x)]
        )
        for tag, spec in specs.items():
            z = live if tag == "live" else thin(live, spec["basis"])
            if key == "single" and tag + "_sample" not in extra:
                extra[tag + "_sample"] = z[:8]
                extra[tag + "_decoded"] = (
                    z[:8] @ spec["direct"][0] + spec["direct"][1]
                ).reshape(-1, 512, 4)
                extra[tag + "_input"] = x[:8]
            if key == "single":
                scales = p["scale"][p["single"][start : start + len(z), 2]]
                result[tag + "_direct"].setdefault("price", []).append(
                    price_error(z, spec, x, scales)
                )
            for head in ("direct", "ridge"):
                out = result[tag + "_" + head]
                if ix is None:
                    add_price(out, key, *read(z, head, spec))
                elif key == "turn":
                    out[key].append(stored(uv(z, spec, head, ix)))
                else:
                    shaped = z.reshape(-1, len(OBS), z.shape[-1])
                    out[key].append(
                        stored(uv(shaped, spec, head, ix).reshape(-1, 2, len(OBS), 2))
                    )
        if key == "single":
            start += len(x)
    return {k: join(v) for k, v in result.items()}, extra
