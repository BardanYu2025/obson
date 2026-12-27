"""Low capacity heads. Training, chronological selection and inference have separate inputs."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .ladder import DESIGN
from .horizon import SPEC
from .budget import layout

METHODS = ("linear", "mlp", "cosine")


def score(p, y):
    return torch.stack(
        (
            (p[:, :3] - y[:, :3]).square().sum(1),
            (p[:, 3] - y[:, 3]).abs(),
            (p[:, 4] - y[:, 4]).abs(),
        ),
        1,
    )


def standardize(train, valid, test, scale):
    # Perform all mutations on private device copies. Last column is reserved.
    d = train.shape[1] - 1
    mu = train[:, :d].mean(0)
    rms = train[:, :d].var(0, unbiased=False).sum().sqrt()
    rms = torch.where(rms > 0, rms, 1.0)
    mean = scale[0].mean()
    std = scale[0].std(unbiased=False)
    std = torch.where(std > 0, std, 1.0)
    for x, s in zip((train, valid, test), scale, strict=True):
        x[:, d] = (s - mean) / std

    def normalize():
        for x in (train, valid, test):
            x[:, :d].sub_(mu).div_(rms)

    return normalize, dict(
        mean=mu.cpu().numpy(),
        rms=rms.cpu().numpy(),
        scale_mean=mean.cpu().numpy(),
        scale_sd=std.cpu().numpy(),
    )


@torch.no_grad()
def neighbors(train, queries, outcomes, extra, only):
    """Exact search. Average boundary ties across the entire training bank."""
    k = SPEC["neighbors"]
    if not k <= len(train):
        raise ValueError("too few independent labels")

    def normalize(x):
        g = x[:, -1:]
        if only:
            return F.normalize(torch.cat((torch.ones_like(g), g), 1), dim=1)
        a = F.normalize(x[:, :-1], dim=1)
        return (
            F.normalize(torch.cat((a, torch.ones_like(g), g), 1), dim=1) if extra else a
        )

    # Build in tiles: one full bank per query block only on the score axis.
    width = 2 if only else train.shape[1] - 1 + 2 * int(extra)
    ref = train.new_empty((len(train), width))
    for j in range(0, len(ref), 4096):
        ref[j : j + 4096] = normalize(train[j : j + 4096])
    out = []
    for part in queries.split(128):
        sim = normalize(part) @ ref.T
        cut = sim.topk(k, sorted=False).values.amin(1, keepdim=True)
        high = sim > cut
        equal = sim == cut
        share = (k - high.sum(1, keepdim=True)).float() / equal.sum(1, keepdim=True)
        out.append((high.float().addcmul_(share, equal.float()) @ outcomes) / k)
        del sim, high, equal
    return torch.cat(out)


class Head(nn.Module):
    """Each task has separate hidden weights; linear and nonlinear paths never share parameters."""

    def __init__(self, d, hidden, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = hidden
        if hidden:
            self.first = nn.Parameter(torch.randn(d, 3 * hidden, generator=g))
            self.bias = nn.Parameter(torch.zeros(3 * hidden))
            self.direction = nn.Parameter(torch.zeros(hidden, 3))
            self.level = nn.Parameter(torch.zeros(2, hidden))
        else:
            self.linear = nn.Parameter(torch.zeros(d, 5))
        self.offset = nn.Parameter(torch.zeros(5))

    def forward(self, x):
        if self.w:
            z = F.gelu(x @ self.first + self.bias).view(len(x), 3, self.w) / math.sqrt(
                self.w
            )
            y = torch.cat(
                (z[:, 0] @ self.direction, (z[:, 1:] * self.level).sum(-1)), 1
            )
        else:
            y = x @ self.linear
        return y + self.offset


def decode(raw, base, unit):
    return torch.cat(
        ((raw[:, :3] + base[:3]).softmax(1), raw[:, 3:] * unit + base[3:]), 1
    )


def usable(p):
    return torch.cat((p[:, :4], p[:, 4:].clamp_min(0)), 1)


def losses(pred, y, unit):
    # Independently scale both absolute errors. Do not clamp the volatility gradient.
    err = score(pred, y)
    return err[:, 0].mean() + (err[:, 1:] / unit).mean(0).sum()


@torch.no_grad()
def error(model, x, y, base, unit):
    total = x.new_zeros(3, dtype=torch.float64)
    for a, b in zip(x.split(4096), y.split(4096), strict=True):
        total += score(usable(decode(model(a), base, unit)), b).double().sum(0)
    return (total / len(x)).cpu().numpy()


def fit(train, y, valid, truth, h, *, schedule=None, snapshots=None, fixed_only=False):
    """No development argument, features or statistics. Refit nothing after selection."""
    if not len(truth) or len(truth) != len(valid) or len(train) != len(y):
        raise ValueError("bad supervised split")
    seed = DESIGN["seed"] + h
    dev = train.device
    models = [Head(train.shape[1], w, seed).to(dev) for w in (0, DESIGN["width"])]
    params = [p for m in models for p in m.parameters()]
    opt = torch.optim.AdamW(
        params,
        lr=DESIGN["learning_rate"],
        weight_decay=DESIGN["weight_decay"],
        fused=dev.type == "cuda",
        foreach=False,
    )
    base = torch.cat(((y[:, :3].sum(0) + 1).log(), y[:, 3:].mean(0)))
    unit = y[:, 3:].std(0, unbiased=False).clamp_min(1.0e-4)
    g = torch.Generator(device=dev).manual_seed(seed)
    if (schedule is None) != (snapshots is None) or (fixed_only and schedule is None):
        raise ValueError("paired stream and snapshots required")
    ref = len(train)
    observe = ()
    if schedule is not None:
        order_all, spec = schedule
        ref = spec["reference"]
        if (
            spec["n"] != len(train)
            or spec["h"] != h
            or spec["seed"] != seed
            or len(order_all) != ref * DESIGN["marks"][-1]
            or snapshots
            or (not fixed_only and ref != len(train))
        ):
            raise ValueError("schedule mismatch")
        observe = tuple(row["step"] for row in spec["marks"])
        marks, sizes = layout(ref)
        if (
            marks != observe
            or order_all.device != dev
            or order_all.dtype != torch.long
            or order_all.ndim != 1
        ):
            raise ValueError("incompatible scheduled batch")
    paths = {}
    trace = []
    matched = {}
    steps = 0
    for epoch in range(1, DESIGN["marks"][-1] + 1):
        order = (
            torch.randperm(len(train), device=dev, generator=g)
            if schedule is None
            else order_all[(epoch - 1) * ref : epoch * ref]
        )
        for idx in order.split(DESIGN["batch"]):
            if schedule is not None and idx.numel() != sizes[steps]:
                raise ValueError("incorrect tail batch")
            xb, yb = train.index_select(0, idx), y.index_select(0, idx)
            opt.zero_grad(set_to_none=True)
            loss = sum(losses(decode(m(xb), base, unit), yb, unit) for m in models)
            loss.backward()
            opt.step()
            steps += 1
            if steps in observe:
                snapshots[steps] = [
                    {k: v.detach().clone() for k, v in m.state_dict().items()}
                    for m in models
                ]
            if not fixed_only and steps in DESIGN["diagnostic_steps"]:
                # Validation-only comparison at common update counts, never a selection candidate.
                matched[str(steps)] = {
                    k: error(m, valid, truth, base, unit).tolist()
                    for k, m in zip(METHODS[:2], models, strict=True)
                }
        if fixed_only or epoch not in DESIGN["marks"]:
            continue
        line = dict(epoch=epoch, updates=steps)
        for method, m in zip(METHODS[:2], models, strict=True):
            a = error(m, train, y, base, unit)
            b = error(m, valid, truth, base, unit)
            if not np.isfinite([a, b]).all():
                raise ValueError("invalid reader")
            line[method] = dict(train=a.tolist(), calibration=b.tolist())
            paths[method, epoch] = {
                k: v.detach().clone() for k, v in m.state_dict().items()
            }
        trace.append(line)
    if schedule is not None and (
        steps != spec["updates"] or tuple(snapshots) != observe
    ):
        raise ValueError("missing budget comparison")
    if fixed_only:
        return models, paths, base, unit, {}
    selected = {}
    for method in METHODS[:2]:
        indices = np.argmin([t[method]["calibration"] for t in trace], axis=0)
        selected[method] = [trace[i]["epoch"] for i in indices]
    return (
        models,
        paths,
        base,
        unit,
        dict(
            selected=selected,
            same_updates=matched,
            curve=trace,
            seed=seed,
            parameters={
                m: sum(p.numel() for p in model.parameters())
                for m, model in zip(METHODS[:2], models, strict=True)
            },
        ),
    )


@torch.no_grad()
def predict(result, query):
    models, paths, base, unit, info = result
    outputs = {}
    weights = dict(base=base, unit=unit)
    for method, model in zip(METHODS[:2], models, strict=True):
        best = info["selected"][method]
        pieces = []
        for epoch in sorted(set(best)):
            state = paths[method, epoch]
            model.load_state_dict(state)
            p = usable(decode(model(query), base, unit))
            pieces.append(
                p
                * query.new_tensor(
                    [best[0] == epoch] * 3 + [best[1] == epoch, best[2] == epoch]
                )
            )
            for name, v in state.items():
                weights[f"{method}_{epoch}_{name}"] = v
        outputs[method] = sum(pieces)
    return outputs, {name: v.cpu().numpy() for name, v in weights.items()}


@torch.no_grad()
def fixed_predictions(
    result, snapshots, train, y, valid, truth, later, later_y, queries
):
    """No model selection. Load the exact same weights for all data splits at each step."""
    models, _, base, unit, _ = result
    out = {k: [] for k in METHODS[:2]}
    rows = []
    stored = {"base": base.cpu().numpy(), "unit": unit.cpu().numpy()}
    for step, states in snapshots.items():
        row = {"step": step}
        for k, m, state in zip(METHODS[:2], models, states, strict=True):
            m.load_state_dict(state, strict=True)
            errs = [
                error(m, a, b, base, unit)
                for a, b in ((train, y), (valid, truth), (later, later_y))
            ]
            if not np.isfinite(errs).all():
                raise ValueError("invalid fixed-step losses")
            row[k] = dict(
                zip(
                    ("train", "calibration", "forward"),
                    [a.tolist() for a in errs],
                    strict=True,
                )
            )
            out[k].append(usable(decode(m(queries), base, unit)))
            for name, value in state.items():
                stored[f"{k}_{step}_{name}"] = value.cpu().numpy()
        rows.append(row)
    return out, rows, stored
