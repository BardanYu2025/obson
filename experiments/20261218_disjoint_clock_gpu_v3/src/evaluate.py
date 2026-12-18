"""One common evaluation, without a training-arm argument anywhere in the scoring path."""

import numpy as np
import torch

from .challenge import edge_scores, excess
from .identity import CFG, atomic, save
from .order import order_scores, reference_views
from .questions import event, fields, rv
from .readout import (
    coefficients,
    direct,
    encode,
    events,
    fixed_price,
    indices,
    learned,
    read_events,
    structure,
)
from .scoring import summary
from .targets import questions
from .train import ARMS, Trial, fingerprint


def archive(path, arrays):
    with atomic(path) as temp, temp.open("wb") as f:
        np.savez(f, **arrays)


def fixed_scores(bars, p, folder):
    print("Fixed arithmetic controls and price upper bounds", flush=True)
    truth = questions(bars, p)
    archive(folder / "truth.npz", truth)
    options = fixed_price(bars, p)
    for k in ("turn", "edge", "pair", "pulse"):
        pred = event(options["oracle"][k])
        y = truth[k]
        if not np.all(
            pred == (y[:, None, :] if k in ("turn", "edge") else y[:, :, None])
        ):
            raise ValueError("oracle address failure " + k)
    out = {}
    for k, t in options.items():
        out[k] = summary(t, truth, p)
        out[k]["edges"] = edge_scores(t["edge"], truth["edge"], p)
        archive(folder / (k + ".npz"), t)
    out["order"] = {}
    for tag, view in reference_views(bars, p).items():
        out["order"][tag], z = order_scores(view, p)
        check, more = excess(view, p)
        out["order"][tag]["challenge"] = check
        archive(folder / (tag + ".npz"), {**z, **more})
    save(folder / "fixed.json", out)
    return out, truth, options["half"]


def evaluate(t, bars, p, truth, half, folder):
    if t.i != CFG["steps"]:
        raise ValueError("only last checkpoint")
    init = Trial(t.seed, t.device)
    if init.init != t.init:
        raise ValueError("zero identity")
    scores = {}
    weights = {}
    for tag, model in [("zero", init.models["prior"]), *t.models.items()]:
        model.eval()
        weights[tag] = fingerprint(model)
        print(
            f"Scoring seed {t.seed} {tag}: single, local, full, 64 shifts, four-way tests",
            flush=True,
        )
        main, probe, forced, views, samples = learned(model, bars, p)
        main.update(
            events(bars, p, lambda x, ix, model=model: read_events(model, x, ix))
        )
        # The direct price channel is the ONLY source of returns. Replacing
        # it by stored FP16 returns is identical to the half control on these tasks.
        for k in ("turn", "edge", "pair", "pulse"):
            forced[k] = half[k]
        if not np.array_equal(forced["far"], half["far"]):
            raise ValueError("swap")
        order, raw = order_scores(views, p)
        extra, answers = excess(views, p)
        records = dict(
            blank=null_witness(model),
            challenge=extra,
            edges=edge_scores(main["edge"], truth["edge"], p),
            direct=summary(main, truth, p),
            structure=summary(probe, truth, p),
            replace=summary(forced, truth, p),
            order=order,
        )
        scores[tag] = records
        details = {
            **main,
            **{"contrast_" + k: v for k, v in answers.items()},
            **{"structure_" + k: v for k, v in probe.items()},
            **{
                "replace_" + k: v
                for k, v in forced.items()
                if k not in ("turn", "edge", "pair", "pulse")
            },
            **{"order_" + k: v for k, v in raw.items()},
        }
        archive(folder / f"{t.seed}-{tag}-raw.npz", details)
        archive(folder / f"{t.seed}-{tag}-readers.npz", samples)
        if fingerprint(model) != weights[tag]:
            raise ValueError("evaluation mutated weights")
    save(folder / f"score-{t.seed}.json", dict(scores=scores, weights=weights))
    return scores


def watch(t, p, bars):
    # Same train-only view, never used for selection.
    t.capture()
    x = fields(bars, p, p["fit"])
    goal = rv(x)[0]

    def monitor(net):
        d = encode(net, x)[:, :512]
        return float(np.abs(d - goal).mean())

    t.history.append(
        dict(step=t.i, training_return_mae={k: monitor(m) for k, m in t.models.items()})
    )


def replay(t, x):
    result = {}
    for key in ARMS:
        m = t.models[key]
        z = encode(m, x)
        q, w, b = coefficients(m)
        y = direct(z, structure(z, q), w, b)
        result[key] = (torch.from_numpy(z.copy()), torch.from_numpy(y))
    return result


def null_witness(model):
    # Same mask, same padding, no price signal. The contrast must give ties.
    from .order import halves

    panel_rows = np.zeros((4, 4), dtype="i8")
    panel_rows[:, 3] = [0, 0, 1, 1]
    panel = {k: panel_rows for k in ("single", "opposite", "pairs", "turn")}
    panel["offday"] = np.array([2, 3, 0, 1])
    blank = np.zeros((4, 512, 4), dtype="f4")
    q = coefficients(model)[0]
    views = {}
    for i, mask in enumerate((0, 1, None)):
        x = encode(model, blank, mask)
        views[0, i] = views[1, i] = halves(structure(x, q), mask)
    before = order_scores(views, panel)[0]
    after = excess(views, panel)[0]
    if not all(
        r["ties"] == r["questions"] and r["score"] == 0.5 for r in after.values()
    ):
        raise ValueError("position-only score not neutral")
    return dict(
        original={k: v["score"] for k, v in before.items()},
        corrected={k: v["score"] for k, v in after.items()},
    )


def checks(t, sample):
    from .core import visible
    from .order import compare
    from .questions import synthetic
    from .readout import rolling
    from .targets import pair_inputs

    _, x, _, mask, left = sample
    model = t.models["prior"]
    for show in (mask, left, ~left):
        v = torch.tensor(x, device=t.device)
        m = torch.tensor(show, device=t.device)
        swapped = torch.where(m[..., None], v, torch.ones_like(v) * 100)
        swapped[:, 1:, 0] += 10 * (~m[:, :-1])
        if not torch.equal(visible(v, m), visible(swapped, m)):
            raise ValueError("hidden quote reached the network")
    if (
        not np.all(left == left[0])
        or not np.all(left[:, ::2] != left[:, 1::2])
        or not (mask.sum(1) == 256).all()
    ):
        raise ValueError("incorrect visibility")
    z = encode(model, x)
    if z.dtype != np.float16 or z.shape != (len(x), 1024):
        raise ValueError("storage")
    q, w, b = coefficients(model)
    y = direct(z, structure(z, q), w, b)
    if not np.isfinite(y).all():
        raise ValueError("price")
    print("Zero price control", null_witness(model), flush=True)
    a = np.arange(16)[None, :, None].astype("f8")
    if not (compare(a, a) == 1).all() or not (compare(a, -a) == 0).all():
        raise ValueError("order witness")
    xx, pos, lab = synthetic()
    src = pair_inputs(xx)
    addresses = (np.repeat(pos, 2)[:, None] - np.array([0, 1, 32, 33, 64])).reshape(
        -1, 1
    )
    predicted = event(indices(rv(src)[0], addresses)).reshape(len(pos), 2, 5)
    if not (predicted == lab[:, :, None]).all():
        raise ValueError("price witness")
    frozen = np.zeros((3, 575, 4), dtype="f8")
    frozen[:, 0, 0] = 1
    if rolling(frozen).any() or event(np.zeros((3, 2))).any():
        raise ValueError("flat witness")
