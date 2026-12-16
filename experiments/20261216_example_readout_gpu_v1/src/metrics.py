"""CPU scoring with no access to parameters. Reload stored vectors before scoring."""

import numpy as np
from .identity import CFG, SOURCE, atomic, sha
from .data import offset_array, digest, raw
from .encoding import integer, store, values
from .panel import canonical, fixed_views, question, score as locate
from .profile import relation_profile
from .search import (
    P,
    similarity,
    norm,
    ranks,
    supports,
    score,
    labels,
    read_region,
    write,
)
from .readers import direction, macro, revision, structure, regression


def archive(path, data):
    with atomic(path) as tmp:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **data)
    return sha(path)


def reload_bank(path):
    with np.load(path, allow_pickle=False) as z:
        result = {k: z[k] for k in z.files}
    if any(
        x.shape != (len(x), 128 if k in ("time", "activity") else 256)
        or x.dtype != np.float16
        or not np.isfinite(x).all()
        for k, x in result.items()
    ):
        raise ValueError("not serialized 512-byte states")
    return result


def frame(seq, bars, p, calibration):
    ix = offset_array(seq)
    part = ("calibration" if calibration else "development") + str(p)
    if SOURCE["panels"][part] != dict(count=len(ix), offsets=digest(ix)):
        raise ValueError("wrong panel " + part)
    q = integer(raw(bars, ix))
    addr = np.random.default_rng(P["draw_seed"] + p + 100 * int(calibration)).integers(
        0, 407, len(q)
    )
    obs = q[:, 1:]
    c = q[:, :, 3].astype("f8") / 10000.0
    f = dict(
        offset=ix,
        product=np.array([v[0] for v in seq]),
        block=np.array([v[1] for v in seq]),
        starts=addr,
        old=structure(c[:, 1:]),
        delta=revision(c[:, :-1], c[:, 1:], 3),
        repeated=labels(obs[:, :, 3])["repeated"],
    )
    for s in (1, -1):
        y = question(obs, addr, s, 47, 59)
        f[str(s)] = y
        f["rank" + str(s)] = np.where(y[:, 0] == 3, 1, np.where(y[:, 0] == 2, -1, 0))
    return f


def examples(a, b, key):
    prod, dev = a["product"], b["product"]
    names = np.unique(prod)
    if not np.array_equal(names, np.unique(dev)):
        raise ValueError("product folds")
    seed = P["seed"] + (0 if key == "repeated" else int(key[4:]))
    rng = np.random.default_rng(seed)
    result = []
    for j in range(2):
        bank = np.flatnonzero(np.isin(prod, names[j::2]))
        queries = np.flatnonzero(np.isin(dev, names[1 - j :: 2]))
        idx = supports(a[key][bank], rng)
        result.append((bank, queries, idx))
    witness = np.stack([rows[idx] for rows, _, idx in result])
    return result, witness


def retrieve(a, b, key, x, y, draws, cosine=False):
    out = np.empty((len(y), P["repeats"]))
    for bank, queries, draw in draws:
        u = x[bank].astype("f8")
        v = y[queries].astype("f8")
        kernel = norm(v) @ norm(u).T if cosine else similarity(u, v)
        out[queries] = ranks(kernel, draw)
    if not np.isfinite(out).all():
        raise ValueError("score")
    block, inv = np.unique(b["block"], return_inverse=True)
    credit, count, top = score(b[key], out, b["product"], inv)
    if len(block) != 27 or (count == 0).any():
        raise ValueError("unsupported cells")
    return dict(
        auc=float((credit.sum(0) / count.sum()).mean()),
        p10=float(top.mean()),
        count=count.tolist(),
        block_credit=credit.mean(1).tolist(),
        cells=int(count.sum()),
    ), out


def select(code, starts):
    return code[np.arange(len(code))[:, None], starts[:, None] + np.arange(106)]


def fixed(f, bars):
    q = integer(raw(bars, f["offset"]))[:, 1:]
    code = store(q)
    expected = fixed_views(canonical(q))["feedback422"][:, :, [3, 1, 2]]
    if not np.array_equal(values(code), expected):
        raise ValueError("price feedback")
    window = select(code, f["starts"])
    x = values(window).astype(float)[:, :, [1, 2, 0]]
    return dict(
        activity_feedback422=relation_profile(x, 47, True),
        profile_feedback422=relation_profile(x, 47),
        late=read_region(write(q), 384),
    ), expected


def verify_reference(cal, dev, bars):
    a, _ = fixed(cal, bars)
    b, price = fixed(dev, bars)
    receipt = {}
    for s in ("1", "-1"):
        expected = SOURCE["strong"][s]
        key = "rank" + s
        draws, w = examples(cal, dev, key)
        if digest(w) != expected["support"] or digest(dev[s]) != expected["labels"]:
            raise ValueError("unmatched supports or queries")
        test = question(price[:, :, [0, 1, 2, 0]], dev["starts"], int(s), 47, 59)
        metric = locate(dev[s], test, dev["block"])
        if abs(metric["macro"] - expected["known"]) > 1e-12:
            raise ValueError("location rule")
        for name in ("activity_feedback422", "profile_feedback422"):
            val, _ = retrieve(cal, dev, key, a[name], b[name], draws)
            old = expected["fixed"][name]
            for k in ("auc", "count", "block_credit", "p10"):
                np.testing.assert_allclose(val[k], old[k], rtol=0, atol=1e-10)
        receipt[s] = dict(
            support=digest(w),
            labels=digest(dev[s]),
            location=expected["known"],
            auc=expected["fixed"]["activity_feedback422"]["auc"],
        )
    result, _ = retrieve(
        cal, dev, "repeated", a["late"], b["late"], examples(cal, dev, "repeated")[0]
    )
    old = SOURCE["previous_legacy"]["late"]
    np.testing.assert_allclose(
        [result["auc"], result["p10"]],
        [old["auc"], old["precision10"]],
        rtol=0,
        atol=1e-10,
    )
    return receipt


def readers(a, bank):
    x = bank["whole"].astype(float)
    return dict(
        single=regression(x, a["old"], True),
        delta=regression(
            x - bank["previous"].astype(float), a["delta"][:, None], False
        ),
    )


def read_old(weights, frame, bank):
    x = bank["whole"].astype(float)
    o = x @ weights["single"][:-1] + weights["single"][-1]
    d = (
        (x - bank["previous"].astype(float)) @ weights["delta"][:-1]
        + weights["delta"][-1]
    )[:, 0]
    if not (np.isfinite(o).all() and np.isfinite(d).all()):
        raise FloatingPointError()
    score, conf, _ = macro(frame["delta"], d)
    return dict(
        order=direction(frame["old"][:, 0], o[:, 0]),
        longest=float(abs(o[:, 1] - frame["old"][:, 1]).mean()),
        reentry=float(abs(o[:, 2] - frame["old"][:, 2]).mean()),
        macro=score,
        confusion=conf.tolist(),
    )


def rank_all(cal, dev, a, b):
    stats = {}
    detail = {}
    for side in ("1", "-1", "repeated"):
        key = "rank" + side if side != "repeated" else side
        draws, w = examples(cal, dev, key)
        detail[key + "_draws"] = w
        row = {}
        for part in (
            ["whole"]
            if key == "repeated"
            else ["whole", "address", "shifted", "time", "activity", "shuffled"]
        ):
            src = "address" if part == "shuffled" else part
            x, y = a[src], b[src]
            if part == "shuffled":
                y = np.roll(y, len(y) // 2, axis=0)
            v, preds = retrieve(cal, dev, key, x, y, draws)
            row[part] = v
            if part in ("whole", "address"):
                detail[key + "_" + part] = preds
                row[part + "_cosine"] = retrieve(cal, dev, key, x, y, draws, True)[0]
        stats[side] = row
    return stats, detail


def paired(a, b):
    if a["count"] != b["count"] or len(a["count"]) != 27:
        raise ValueError("paired cells")
    w = np.random.default_rng(CFG["panel_seed"]).multinomial(
        27, np.ones(27) / 27, CFG["draws"]
    )
    change = np.subtract(a["block_credit"], b["block_credit"])
    den = w @ a["count"]
    if min(den) <= 0:
        raise ValueError("missing block")
    return dict(
        delta=a["auc"] - b["auc"],
        ci95=np.quantile((w @ change) / den, [0.025, 0.975]).tolist(),
        p10_change=a["p10"] - b["p10"],
        won=int((change > 0).sum()),
    )


def seed_decision(seed, metrics):
    a, b = metrics["example"], metrics["control"]
    gates = {}
    for side in ("1", "-1"):
        v = a["search"][side]["address"]
        control = paired(v, b["search"][side]["address"])
        strong = SOURCE["strong"][side]
        baselines = {k: paired(v, o) for k, o in strong["fixed"].items()}
        whole = paired(a["search"][side]["whole"], b["search"][side]["whole"])
        gates[side] = dict(
            whole_vs_control=whole,
            whole_signal=whole["delta"] >= CFG["control_gain"]
            and whole["ci95"][0] > 0
            and whole["p10_change"] >= -CFG["max_p10_drop"],
            vs_control=control,
            vs_fixed=baselines,
            signal=control["delta"] >= CFG["control_gain"]
            and control["ci95"][0] > 0
            and control["p10_change"] >= -CFG["max_p10_drop"],
            value=all(
                z["delta"] >= CFG["fixed_gain"] and z["ci95"][0] > 0
                for z in baselines.values()
            ),
            location=a["local"][side]["macro"]
            >= strong["known"] - CFG["retention_drop"],
        )
    old = SOURCE["old_u"][str(seed)]
    previous = a["legacy"]["1"]
    retention = {
        k: (
            previous[k] <= ref * CFG["retention_error"]
            if k in ("longest", "reentry")
            else previous[k] >= ref - CFG["retention_drop"]
        )
        for k, ref in old.items()
    }
    retention["repeated"] = (
        a["search"]["repeated"]["whole"]["auc"]
        >= SOURCE["previous_legacy"]["current" + str(seed)]["auc"]
        - CFG["retention_drop"]
    )
    return dict(
        sides=gates,
        retention=retention,
        exact_order=all(v["six_correct"] == v["n"] for v in a["swap"].values()),
    )


def decide(reports):
    if set(reports) != set(CFG["seeds"]):
        raise ValueError("must finish two pairs")
    seeds = {str(k): v["verdict"] for k, v in reports.items()}
    both = [side for d in seeds.values() for side in d["sides"].values()]
    if len(both) != 4:
        raise ValueError("both directions")
    signal = all(x["signal"] for x in both)
    stronger = signal and all(x["value"] for x in both)
    whole_signal = all(x["whole_signal"] for x in both)
    preserved = all(all(d["retention"].values()) for d in seeds.values())
    return dict(
        seeds=seeds,
        signal=signal,
        beats_fixed=stronger,
        historical_thresholds=preserved,
        whole_signal=whole_signal,
        localization_noninferior=all(x["location"] for x in both),
        exact_order=all(d["exact_order"] for d in seeds.values()),
        scope=(
            "stop_example_objective"
            if not signal
            else "signal_only_keep_simple"
            if not stronger
            else "addressed_only"
            if not (preserved and whole_signal)
            else "candidate_for_separate_confirmation"
        ),
        general_embedding_accepted=False,
        holdout=False,
    )
