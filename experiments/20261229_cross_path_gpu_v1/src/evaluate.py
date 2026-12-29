"""Finish all comparisons before joining labels. No fitted reader."""

import itertools
import numpy as np
import torch
from torch.nn import functional as F
from .questions import coordinates, TEST, TASKS, filters, eligible, count
from .train import project
from .use import direction
from .bank import raw, encode_queries
from .identity import CFG, atomic, save

CONTROLS = ("native", "fixed", "ordered", "plain", "mismatch", "wrong", "cos_joint")


def win(m):
    return (1 + np.sign(m)) * 0.5


def margin(queries, first, second):
    # Only stored FP32 content. One record per candidate for both tasks and all spans.
    d, small = direction(queries)
    score = (d * (first.double() - second.double())).sum(-1)
    return score.masked_fill(small, 0).T, small.T


def cosine(x, a, b):
    def unit(y):
        return F.normalize(y.double(), dim=-1)

    return (unit(x) * (unit(a) - unit(b))).sum(-1)


def ranks(q):
    # Zero-centred within-window mid-ranks, including exact ties.
    x = q.flatten(1).contiguous()
    t = x.sort(dim=1).values
    return (
        torch.searchsorted(t, x) + torch.searchsorted(t, x, right=True) - x.size(1)
    ).double()


def array(x):
    if not torch.isfinite(x).all():
        raise FloatingPointError("invalid score")
    return x.detach().cpu().numpy()


def written(x, p):
    return project(x, p).float() if p is not None else x


@torch.no_grad()
def scores(net, w, z, ids, models):
    """No outcome or stratum input. Encode candidates once, prior to forming questions."""
    dev = next(net.parameters()).device
    names = ["native", "raw", *models]
    native = torch.from_numpy(z[:, 3:].copy()).to(dev)
    quote = torch.as_tensor(w.price, device=dev)
    log = quote.log()
    ref = torch.cat([raw(x) for x in quote.split(256)])
    saved = {}
    for name in names:
        x = ref if name in ("raw", "raw_joint") else native
        saved[name] = torch.cat([written(t, models.get(name)) for t in x.split(512)])
    pieces = []
    for start in range(0, len(ids), 128):
        idx = torch.as_tensor(ids[start : start + 128], device=dev)
        i, j, k = idx.T
        global_ = {}
        r = ranks(quote[idx.flatten()]).view(len(i), 3, -1)
        global_["rank"] = array(cosine(*r.unbind(1)))
        for name, v in saved.items():
            global_["cos_" + name] = array(cosine(v[i], v[j], v[k]))
        steps = []
        for n in TEST:
            part = {}
            v = coordinates(log[idx.flatten()], n).view(len(i), 3, 2, 2, -1)
            a, b, c = v.unbind(1)
            part["formula"] = array((a * b).sum(-1).prod(-1) - (a * c).sum(-1).prod(-1))
            variants = encode_queries(net, log[i], n)
            quotes = encode_queries(None, log[i], n)
            for name, v in saved.items():
                x = quotes if name in ("raw", "raw_joint") else variants
                changes = written(x.flatten(0, 1), models.get(name)).view_as(x)
                q = torch.cat([v[i, None], changes], 1)
                m, tie = margin(q, v[j], v[k])
                part[name] = array(m)
                part["weak_" + name] = array(tie)
            part["wrong"] = part["joint"][:, ::-1].copy()
            steps.append(part)
        pieces.append(
            {
                **global_,
                **{key: np.stack([s[key] for s in steps], axis=1) for key in steps[0]},
            }
        )
        if start % 512 == 0:
            print("Example retrieval", start, "/", len(ids), flush=True)
    return {k: np.concatenate([v[k] for v in pieces]) for k in pieces[0]}


def intervals(values, mask, group):
    # One multinomial weight per cluster shared by spans and arms. Equal weight per span.
    used = mask.any(1)
    _, id = np.unique(group[used], return_inverse=True)
    labels = np.eye(int(id.max()) + 1)[id].T
    den = labels @ mask[used].astype(float)
    num = np.einsum("gn,ns,nsk->gsk", labels, mask[used], values[used], optimize=True)
    g = len(labels)
    weights = np.random.default_rng(20261229).multinomial(
        g, np.full(g, 1 / g), size=CFG["bootstrap"]
    )
    counts = weights @ den
    good = (counts > 0).all(1)
    if good.sum() < CFG["bootstrap"] * 0.99:
        return None
    means = (weights[good] @ num.reshape(g, -1)).reshape(-1, *num.shape[1:]) / counts[
        good, :, None
    ]
    return np.quantile(means.mean(1), [0.025, 0.975], axis=0).T


def paired(b, m, rows):
    names = list(rows)
    v = np.stack(list(rows.values()), axis=-1)
    cells = [count(t, b) for t in m.T]
    supported = eligible(cells)
    if not m.any(0).all():
        return dict(cells=cells, supported=False, stats={})
    avg = np.array([v[t, i].mean(0) for i, t in enumerate(m.T)])
    info = {k: intervals(v, m, b[k]) for k in ("product", "block")}
    stats = {}
    for i, name in enumerate(names):
        stats[name] = dict(
            by_span=avg[:, i].tolist(),
            mean=float(avg[:, i].mean()),
            **{
                key: (val[i].tolist() if val is not None else None)
                for key, val in info.items()
            },
        )
    return dict(
        cells=cells,
        stats=stats,
        supported=supported and all(v is not None for v in info.values()),
    )


def switch(y, value):
    hits = []
    counts = []
    for i, j in itertools.combinations(range(3), 2):
        m = y[:, i] * y[:, j] < 0
        # Both must be strict wins. Abstention never counts as both.
        counts.append(int(m.sum()))
        hits.append(int(((value[m, i] == 1) & (value[m, j] == 1)).sum()))
    return dict(n=counts, both=hits)


def positive(row):
    return row["product"][0] > 0 and row["block"][0] > 0


def decide(main, adverse):
    if not main["supported"]:
        return {"status": "insufficient", "pass": False}
    s = main["stats"]
    baseline = s["joint"]
    clear = baseline["mean"] >= CFG["threshold"] and min(baseline["by_span"]) > 0.5
    beats = {
        k: bool(v["mean"] >= CFG["gain"] and positive(v))
        for k, v in s.items()
        if k != "joint"
    }
    passed = clear and all(beats[k] for k in CONTROLS)
    negative = adverse["stats"].get("joint")
    depends = bool(
        negative
        and all(
            negative[g] is not None and negative[g][1] < 0.5
            for g in ["block", "product"]
        )
    )
    status = (
        "direction_dependent"
        if depends
        else "insufficient_adverse"
        if not adverse["supported"]
        else "mechanism"
        if passed
        else "unconfirmed"
    )
    return {
        "status": status,
        "pass": status == "mechanism",
        "gain_checks": beats,
        "beyond_raw": status == "mechanism" and beats["raw_joint"] and beats["raw"],
        "beyond_formula": status == "mechanism" and beats["formula"] and beats["net"],
    }


def mean(x, m):
    return [
        float(a[t].mean()) if t.any() else None for a, t in zip(x.T, m.T, strict=True)
    ]


def summarize(b, result):
    summary = {}
    for k, kind in enumerate(TASKS):
        y = b["truth"][:, :, k]
        margins = {
            name: (u[:, :, k] if u.ndim == 3 else u[:, None])
            for name, u in result.items()
            if name != "rank" and not name.startswith("weak_")
        }
        margins.update(net=b["net"], nuisance=b["nuisance"])
        wins = {name: win(y * u) for name, u in margins.items()}
        for name, group in [("held", b["held"]), ("seen", ~b["held"])]:
            if not group.any():
                continue
            use = {key: m & group[:, None] for key, m in filters(b, k).items()}
            # Report continuous confounds even when strict calipers have little support.
            m = use["same"]
            dist = b["dist"]
            if m.any(0).all():
                for j, label in enumerate(("return", "vol", "gap")):
                    med = np.array(
                        [np.median(dist[r, i, j]) for i, r in enumerate(m.T)]
                    )
                    use["near_" + label] = m & (dist[:, :, j] <= med)
            delta = {
                key: wins["joint"] - u for key, u in wins.items() if key != "joint"
            }
            main = paired(b, m, dict(joint=wins["joint"], **delta))
            adverse = paired(b, use["misleading"], dict(joint=wins["joint"]))
            local = dict(
                main=main,
                adverse=adverse,
                diagnosis=decide(main, adverse),
                accuracy={
                    nm: {c: mean(u, r) for c, u in wins.items()}
                    for nm, r in use.items()
                },
                n={nm: r.sum(0).tolist() for nm, r in use.items()},
                switch={nm: switch(y * group[:, None], v) for nm, v in wins.items()},
                weak={
                    nm: mean(u[:, :, k], use["all"])
                    for nm, u in result.items()
                    if nm.startswith("weak_")
                },
                global_rank={
                    nm: float(win(result["rank"][group] * u[group]).mean())
                    for nm, u in result.items()
                    if nm.startswith("cos_")
                },
            )
            summary[kind + "_" + name] = local
    return summary


def evaluate(net, w, z, boards, models, folder):
    outcome = {}
    for key, b in boards.items():
        raw_scores = scores(net, w, z, b["ids"], models)
        with atomic(folder / (key + ".npz")) as path:
            with path.open("wb") as f:
                np.savez_compressed(f, **b, **raw_scores)
        result = summarize(b, raw_scores)
        save(folder / (key + ".json"), result)
        outcome[key] = {k: v["diagnosis"] for k, v in result.items()}
    return outcome
