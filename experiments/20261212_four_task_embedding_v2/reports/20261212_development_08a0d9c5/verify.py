"""Recompute development evidence using local released scoring arithmetic, no networks or weights.
Run .venv/bin/python -B <this file> /path/to/development-review.tar.gz
The signed-off protocol and the exploratory retrieval diagnostics are kept separate.
"""

import numpy as np
import io
import tarfile
import json
import hashlib
import sys
from numpy.testing import assert_allclose as close

if not __debug__:
    raise RuntimeError("Verification requires Python assertions enabled.")
from pathlib import Path

report = Path(__file__).resolve().parent
base = report.parents[1]
sys.path.insert(0, str(base))
path = Path("/Users/bardan/Downloads/development-review.tar.gz")
if len(sys.argv) > 1:
    path = Path(sys.argv[1])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def readpkg(b, r):
    assert len(b) == r["bytes"] and sha(b) == r["sha256"]
    with tarfile.open(fileobj=io.BytesIO(b), mode="r:gz") as f:
        q = {}
        total = 0
        for m in f:
            total += m.size
            assert (
                m.isfile()
                and m.name not in q
                and ".." not in Path(m.name).parts
                and not Path(m.name).is_absolute()
                and total < 550 * 2**20
            )
            q[m.name] = f.extractfile(m).read()
        assert {k: sha(v) for k, v in q.items()} == r["members"]
    return q


assert (
    sha(Path(str(path) + ".json").read_bytes())
    == "61428e61f08fce57612534375385bc3ccf063ad6fb607e881eb5c0e64daf04e3"
)
out = readpkg(path.read_bytes(), json.loads(Path(str(path) + ".json").read_bytes()))
assert out["release.json"] == (base / "release.json").read_bytes()
d = readpkg(
    out["local/development-review.tar.gz"],
    json.loads(out["local/development-review.tar.gz.json"]),
)


def jo(k):
    return json.loads(out[k])


def ji(k):
    return json.loads(d[k])


def ar(k):
    return np.load(io.BytesIO(d[k]), allow_pickle=False)


def arr(s, p):
    return ar(f"seed-{s}/prices-{p}.npz")


inner = ji("decision.json")
outer = jo("decision.json")
ident = outer["identity"]
resume = jo("continuation.json")
parent = resume["parent"]
panels = json.loads((base / "configs/panels.json").read_text())
assert outer["arms"]["local"] == inner
assert inner["identity"] == dict(ident, arm="local")
assert parent == ident["parent"] and resume == outer["continuation"]
assert (
    ident["release"] == sha(out["release.json"])
    and resume["owner"]["release_commit"] == ident["release_commit"]
)
assert ident["continuation_sha256"] == sha(out["continuation.json"])
assert ident["plan_sha256"] == sha(out["plan.json"])
assert jo("plan.json")["preflight_sha256"] == sha(out["preflight.json"])
assert jo("plan.json")["clock_sha256"] == sha(out["wall-clock.json"])
assert ident["loss_balance_sha256"] == sha(out["loss-balance.json"])
assert (
    panels["catalog"] == ident["catalog"] == jo("qualification.json")["catalog_sha256"]
)
assert ident["loss_weights"] == jo("loss-balance.json")["weights"]
close(ident["loss_weights"], [0.5, 0.225, 0.05, 0.225])
assert ident["paired_initializations"] == jo("initialization-plan.json")["by_seed"]
assert (
    inner["steps"]
    == ident["training_steps"]
    == jo("plan.json")["training_steps"]
    == 24576
)
assert jo("plan.json")["micro_pairs"] == 16 and inner["seeds"] == [42, 43]
assert (
    ji("fit-control.json")["identity"] == parent["identity"]
    and ji("fit-control.json")["seen_window_fit"]
)
for key in out.keys() & d.keys() - {"decision.json"}:
    assert out[key] == d[key]
for rel, h in jo("release.json")["files"].items():
    assert sha((base / rel).read_bytes()) == h
for k, v in jo("plan.json")["identity"].items():
    assert parent["identity"][k] == v
for k in (
    "loss_weights",
    "catalog",
    "training_steps",
    "plan_sha256",
    "paired_initializations",
):
    assert ident[k] == parent["identity"][k]
assert [parent["checkpoints"][s]["step"] for s in ["42", "43"]] == [24576, 12800]


# Only the locally sealed, hash-checked experiment supplies score functions.
from src.score import decision, metrics, score, AGES, NAMES  # noqa: E402
from src.baseline import dct_fields  # noqa: E402
from src.common import BLOCK_DAYS  # noqa: E402


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, float):
        close(a, b, rtol=2e-9, atol=1e-9)
    else:
        assert a == b, (a, b)


def checks(s):
    dr = f"seed-{s}/"
    receipt = jo(f"local/seed-{s}.tar.gz.json")
    saved = ji(dr + "complete.json")
    assert (
        receipt["clean_cuda_restore"] and receipt["checkpoint"] == saved["checkpoint"]
    )
    if s == 42:
        assert receipt["checkpoint"] == parent["checkpoints"]["42"]["sha256"]
    assert (
        ji(dr + "initialization.json")["learned_parameter_sha256"]
        == ident["paired_initializations"][str(s)]
    )
    for key, digest in saved["outputs"].items():
        assert sha(d[dr + key]) == digest
    hist = [ji(dr + f"gradients/{i}.json") for i in range(256, 24577, 256)]
    for h in hist:
        assert (
            h["tasks"] == outer["tasks_every_update"]
            and h["windows"] == 64
            and h["weighted"]
        )
        close(h["loss_weights"], ident["loss_weights"])
    norms = np.array([h["parameters"]["encoder"]["norms"] for h in hist])
    assert np.all(norms > 0) and np.isfinite(norms).all()
    dots = np.array([h["task_dot_actual_adamw_delta"]["encoder"] for h in hist])
    cs = np.array([h["parameters"]["encoder"]["cosines"] for h in hist])

    def data(hs):
        return dict(
            median_norm=np.median(norms[hs], 0),
            negative_dot_fraction=(dots[hs] < 0).mean(0),
            median_cosine_with_R=np.median(cs[hs, 0], 0),
            negative_cosine_with_R=(cs[hs, 0] < 0).mean(0),
        )

    return dict(
        receipt=receipt,
        audits=len(hist),
        encoder=data(slice(None)),
        last_24_audits=data(slice(-24, None)),
        max_gradient_relative_error=max(
            h["task_sum_vs_actual_gradient_relative_error"] for h in hist
        ),
        fixed_training={
            i: ji(dr + f"tasks/{i}.json")["unweighted_losses"]
            for i in (0, 4096, 8192, 12288, 16384, 24576)
        },
    )


def marks(y):
    c = y[..., 3]
    di = (c[:, 1:] > c[:, :-1] * np.exp(0.00005)).astype(int) - (
        c[:, 1:] < c[:, :-1] * np.exp(-0.00005)
    ).astype(int)
    return np.pad(np.where(di[:, :-1] * di[:, 1:] < 0, di[:, :-1], 0), ((0, 0), (1, 1)))


def corr(x, y):
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return (x * y).sum(1) / (
        np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    ).clip(1.0e-12)


def compare(s, p, a):
    y = a["true"]
    z = a["embedding"]
    pred = a["prediction"]
    assert (
        y.shape == pred.shape == (256, 512, 4)
        and z.shape == (256, 768)
        and np.isfinite(z).all()
    )
    ref = panels["development"][str(p)]
    blocks = a["market_block"]
    ok = a["whole_block"]
    for name, k in zip(
        ["addresses", "match", "market_block", "whole_block"],
        ["addresses", "donors", "blocks", "inside"],
    ):
        truth = ref[k]
        if k == "donors":
            truth = [v or [-1, -1] for v in truth]
        assert np.array_equal(a[name], truth), name
    assert np.all(np.diff(a["time"]) >= p) and np.array_equal(
        a["time"][:, -1] // (BLOCK_DAYS[str(p)] * 1440), blocks
    )
    assert (a["match"][ok, 0] >= 0).all()
    raw = ji(f"seed-{s}/metrics.json")[str(p)]
    o, h, low, c = np.moveaxis(y, 2, 0)
    fields = (
        np.stack(
            [
                np.log(c / o[:, :1]),
                np.log(c / o),
                np.log(h / np.maximum(o, c)),
                np.log(np.minimum(o, c) / low),
            ],
            -1,
        )
        * 1e4
    )
    _, approx = dct_fields(fields)
    lev, body, u, lo = np.moveaxis(approx, 2, 0)
    expected = o[:, :1, None] * np.exp(
        np.stack(
            [
                lev - body,
                np.maximum(lev - body, lev) + u,
                np.minimum(lev - body, lev) - lo,
                lev,
            ],
            -1,
        )
        / 1e4
    )
    close(a["dct"], expected, rtol=1e-11)
    alt = dict(
        state=pred,
        dct=a["dct"],
        shuffle=a["shuffle"],
        flat=np.broadcast_to(o[:, 0, None, None], y.shape),
    )
    for name, (up, dn) in [
        ("zero_wicks", (0, 0)),
        ("typical_wicks", raw["typical_wicks_bp"]),
    ]:
        op = pred[..., 0]
        cl = pred[..., 3]
        alt[name] = np.stack(
            [
                op,
                np.maximum(op, cl) + op * up * 1e-4,
                np.minimum(op, cl) - op * dn * 1e-4,
                cl,
            ],
            -1,
        )
    cubes = {}
    for key, v in alt.items():
        assert (v[ok] > 0).all() and np.isfinite(v[ok]).all()
        cubes[key] = np.zeros((len(v), len(AGES), len(NAMES)))
        cubes[key][ok] = np.stack([score(yt, yp) for yt, yp in zip(y[ok], v[ok])])
        same(metrics(cubes[key][ok].sum((0, 1))), raw["whole_window_paired"][key])
    t, m = marks(y[ok]), marks(pred[ok])
    band = {}
    for j, (a0, b0) in enumerate(AGES):
        tag = f"{a0}-{b0}"
        ix = slice(511 - b0, 512 - a0)
        record = decision(cubes, blocks, ok, a["match"][:, 0], j)
        record["paired_baselines"] = {
            k: metrics(u[ok, j].sum(0)) for k, u in cubes.items()
        }
        same(record, raw["bands"][tag])
        x = record["metrics"]
        yt, yp = y[ok, ix], pred[ok, ix]
        close(np.mean(abs(yt - yp) / yt) * 10000, x["price_mae_bp"])
        assert (t[:, ix] != 0).sum() == x["peak"] + x["valley"]
        assert ((t[:, ix] == m[:, ix]) & (t[:, ix] != 0)).sum() == x["hit_peak"] + x[
            "hit_valley"
        ]
        valid = (
            (t[:, ix] != 0)
            & (t[:, ix] == m[:, ix])
            & ((abs(yt - yp) / yt * 1e4).max(2) <= 5)
        )

        def weak(w):
            moves = np.abs(np.diff(np.log(w[ok, :, 3]), axis=1))
            return np.pad(np.minimum(moves[:, :-1], moves[:, 1:]), ((0, 0), (1, 1)))[
                :, ix
            ]

        tw, pw = weak(y), weak(pred)
        hit = (valid & (pw >= 0.5 * tw) & (pw <= 2 * tw)).sum()
        band[tag] = dict(
            pass_tags=[k for k in ["price", "wicks", "turn"] if record[k]],
            n=x["n"],
            mae={
                k: v["price_mae_bp"]
                for k, v in record["paired_baselines"].items()
                if k not in ("zero_wicks", "typical_wicks")
            },
            true=x["peak"] + x["valley"],
            called=x["called_peak"] + x["called_valley"],
            hit=x["hit_peak"] + x["hit_valley"],
            four=x["four"],
            joint=hit,
            wicks_mae=[x["upper_mae_bp"], x["lower_mae_bp"]],
            wicks_long_miss=[x["upper_long_miss_rate"], x["lower_long_miss_rate"]],
            no_deadband=[
                x["strict_quote_order"][k] for k in ("peak_recall", "valley_recall")
            ],
        )
    if p == 1:
        assert band["65-256"]["n"] == 45696
    tc, pc = np.log(y[ok, :, 3]), np.log(pred[ok, :, 3])
    r, q = np.diff(tc, axis=1), np.diff(pc, axis=1)
    return dict(
        bands=band,
        median_path_corr=np.median(corr(tc, pc)),
        median_change_corr=np.median(corr(r, q)),
        median_total_variation_ratio=np.median(abs(q).sum(1) / abs(r).sum(1)),
        median_change_sd_ratio=np.median(q.std(1) / r.std(1)),
        windows=int(ok.sum()),
        blocks=len(np.unique(blocks[ok])),
    )


def scaled(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def retrieve(a, b):
    ok = a["whole_block"]
    prod = a["product"][ok]
    t = a["time"][ok]
    blocks = a["market_block"][ok]
    y = a["true"][ok]
    o, h, low, c = np.moveaxis(y, 2, 0)
    log = np.log(c / o[:, :1])
    r = np.diff(log, axis=1, prepend=0)
    full = scaled(log - log.mean(1, keepdims=True))
    de = log - log[:, :1] - (log[:, -1:] - log[:, :1]) * np.linspace(0, 1, 512)
    de = scaled(de - de.mean(1, keepdims=True))
    last = c[:, -37:]
    order = np.sign(np.argmin(last, 1) - np.argmax(last, 1))
    s = c[:, -128:]
    dd = np.max(np.log(np.maximum.accumulate(s, axis=1) / s), 1) * 1e4
    s = c[:, -96:]
    pos = 100 * (s.max(1) - s[:, -1]) / np.ptp(s, axis=1)
    assert (order != 0).all() and np.isfinite(pos).all()
    features = []
    for n in [16, 64, 256]:
        part = r[:, -n:]
        features.extend(
            [
                part.sum(1),
                np.linalg.norm(part, axis=1),
                np.ptp(log[:, -n:], axis=1),
                abs(np.log(c / o))[:, -n:].mean(1),
                np.log(h / np.maximum(o, c))[:, -n:].mean(1),
                np.log(np.minimum(o, c) / low)[:, -n:].mean(1),
            ]
        )
    # Each comparator uses only its own source sequence; no fitted normalization.
    inputs = {
        "z42": a["embedding"][ok].astype(float),
        "z43": b["embedding"][ok].astype(float),
        "full_path": full,
        "changes": r,
        "stats": np.column_stack(features),
        "8x64": r.reshape(len(log), 8, 64).sum(2),
        "recent_64": log[:, -64:] - log[:, -64:].mean(1, keepdims=True),
    }
    # Additional diagnostic after looking at raw neighbors. Same z and candidate bank;
    # the decoder is used only here to change how the distance is measured.
    strength = np.stack(
        [
            np.log(np.linalg.norm(r[:, -n:], axis=1).clip(1.0e-12))
            for n in [16, 64, 128, 256, 512]
        ],
        1,
    )
    direct = {}
    for key, values in [
        ("42", a["prediction"][ok, :, 3]),
        ("43", b["prediction"][ok, :, 3]),
        ("dct", a["dct"][ok, :, 3]),
    ]:
        sub = np.log(values[:, -64:])
        inputs[key + "_decoded64"] = sub - sub.mean(1, keepdims=True)
        sub = np.log(values)
        inputs[key + "_decoded512"] = sub - sub.mean(1, keepdims=True)
        z = values[:, -37:]
        v = np.sign(np.argmin(z, 1) - np.argmax(z, 1))
        z = values[:, -128:]
        m = np.max(np.log(np.maximum.accumulate(z, axis=1) / z), 1) * 1e4
        z = values[:, -96:]
        f = 100 * (z.max(1) - z[:, -1]) / np.ptp(z, axis=1)
        direct[key] = np.stack([0.5 + 0.5 * v * order, abs(m - dd), abs(f - pos)], 1)
    sim = {k: scaled(x) @ scaled(x).T for k, x in inputs.items()}
    sim["vol_only"] = -np.linalg.norm(strength[:, None] - strength[None, :], axis=2)
    pairs = {}
    order_idx = []
    rows = []
    for i in range(len(y)):
        bank = np.flatnonzero(
            (prod != prod[i]) & (blocks < blocks[i]) & (t[:, -1] < t[i, 0])
        )
        if len(bank) < 10:
            continue
        order_idx.append(i)
        choices = {
            k: bank[np.argsort(-v[i, bank], kind="stable")[:10]] for k, v in sim.items()
        }
        choices["pool"] = bank
        for k, idx in choices.items():
            v = np.sign(order[idx].sum())
            result = [
                0.5 + 0.5 * order[i] * v,
                abs(np.median(dd[idx]) - dd[i]),
                abs(np.median(pos[idx]) - pos[i]),
                np.mean(full[idx] @ full[i]),
                np.mean(de[idx] @ de[i]),
                np.mean(np.sign(log[idx, -1]) == np.sign(log[i, -1])),
            ]
            pairs.setdefault(k, []).append(result)
        rows.append(
            {
                "i": i,
                "n": len(bank),
                "neighbors": {k: list(v) for k, v in choices.items() if k != "pool"},
            }
        )
    cols = [
        "order37_ba",
        "drawdown128_log_bp_mae",
        "retreat96_pp_mae",
        "mean_top10_path_r",
        "mean_top10_detrended_r",
        "net_direction_agreement",
    ]
    ind = np.array(order_idx)
    labels = order[ind]
    assert len(np.unique(labels)) == 2

    def avg(v, axis):
        w = v.mean(axis)
        w[..., 0] = sum(v[..., labels == j, 0].mean(-1) for j in [-1, 1]) / 2
        return w

    unique, ix = np.unique(blocks[ind], return_inverse=True)

    def summary(data):
        data = np.array(data)
        return dict(zip(cols, avg(data, 0)))

    # Paired resampling of query blocks; bank held fixed. Descriptive, no independent test.
    w = np.random.default_rng(675).multinomial(
        len(unique), [1 / len(unique)] * len(unique), size=3000
    )[:, ix]
    w = w[(w[:, labels > 0].sum(1) > 0) & (w[:, labels < 0].sum(1) > 0)]

    def interval(x):
        y = (w @ x) / w.sum(1, keepdims=True)
        y[:, 0] = (
            sum(
                w[:, labels == j] @ x[labels == j, 0] / w[:, labels == j].sum(1)
                for j in [-1, 1]
            )
            / 2
        )
        return dict(zip(cols, np.quantile(y, [0.025, 0.975], axis=0).T))

    gaps = {
        k + " minus " + ref: interval(np.subtract(pairs[k], pairs[ref]))
        for k in ("z42", "z43")
        for ref in ("pool", "full_path", "stats", "8x64", "recent_64")
    }
    direct_scores = {k: dict(zip(cols[:3], avg(v[ind], 0))) for k, v in direct.items()}
    for k in ("42", "43"):
        for ref in ("z" + k, "recent_64"):
            gaps[k + "_decoded64 minus " + ref] = interval(
                np.subtract(pairs[k + "_decoded64"], pairs[ref])
            )
        gaps["z" + k + " minus vol_only"] = interval(
            np.subtract(pairs["z" + k], pairs["vol_only"])
        )
    res = dict(
        direct_from_decoded=direct_scores,
        queries=len(rows),
        query_blocks=len(unique),
        high_first=int((labels > 0).sum()),
        median_candidates=np.median([x["n"] for x in rows]),
        metrics={k: summary(v) for k, v in pairs.items()},
        query_block_intervals=gaps,
        common_top10_mean=np.mean(
            [len(set(q["neighbors"]["z42"]) & set(q["neighbors"]["z43"])) for q in rows]
        ),
    )
    return res, rows


def aux(s, p):
    origin = f"seed-{s}/auxiliary-{p}"
    a = ar(origin + ".npz")
    j = ji(origin + ".json")
    assert np.array_equal(a["addresses"], j["addresses"])
    assert np.all(a["hidden"].sum(1) == 64) and a["z"].shape == (32, 768)
    truth = a["delta_target"]
    pred = a["delta_prediction"]
    err = abs(truth - pred).mean(0)
    close(err[0], j["difference_entering_feature_mae"], atol=1e-6)
    close(err[1, :3], j["difference_exiting_shape_mae"], atol=1e-6)
    x = a["true_fields"].astype(float)
    mask = a["hidden"].astype(bool)

    def hidden_error(k):
        return abs(a[k].astype(float) - x)[mask].mean(0)

    def adjacent(z):
        return abs(z[:16, 1:, 1:] - z[16:, :-1, 1:]).mean((0, 1))

    close(adjacent(x), np.zeros(3), atol=1e-6)
    return dict(
        pairs=16,
        delta_input_mae_entering=err[0],
        delta_input_mae_exiting=err[1, :3],
        delta_zero_mae_entering=abs(truth[:, 0]).mean(0),
        delta_zero_mae_exiting=abs(truth[:, 1, :3]).mean(0),
        shared_bars_abs_difference_body_upper_lower_bp=adjacent(a["prediction_fields"]),
        hidden_position_complete_log_bp=hidden_error("prediction_fields"),
        hidden_position_masked_log_bp=hidden_error("masked_prediction_fields"),
        projection_cosine=j["projection_clean_mask_cosine_mean"],
        loss=j["unweighted_losses"],
    )


def serial(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def calculate():
    result = dict(
        outer_sha256=sha(path.read_bytes()),
        inner_sha256=sha(out["local/development-review.tar.gz"]),
        provenance=ident,
        decision=inner["scope"],
        confirmable=inner["confirmable_scope"],
        fit_control=ji("fit-control.json")["seen_window_checks"],
        training={s: checks(s) for s in (42, 43)},
        periods={},
    )
    scope = {}
    gallery = {}
    for p in (1, 5, 15):
        a, b = [dict(arr(s, p)) for s in (42, 43)]
        for k in [
            "true",
            "addresses",
            "match",
            "product",
            "contract",
            "time",
            "market_block",
            "whole_block",
            "dct",
        ]:
            assert np.array_equal(a[k], b[k])
        f = {s: compare(s, p, one) for s, one in [(42, a), (43, b)]}
        for band in f[42]["bands"]:
            tags = sorted(
                set(f[42]["bands"][band]["pass_tags"])
                & set(f[43]["bands"][band]["pass_tags"])
            )
            if tags:
                scope.setdefault(str(p), {})[band] = tags
        retrieved, rows = retrieve(a, b)
        gallery[p] = (a, b, rows)
        result["periods"][p] = dict(
            reconstruction=f,
            retrieval=retrieved,
            auxiliary={s: aux(s, p) for s in [42, 43]},
        )
    assert scope == inner["scope"]
    assert {k: v for k, v in scope.items() if k in ("1", "5")} == inner[
        "confirmable_scope"
    ]
    return result, gallery


if __name__ == "__main__":
    result, gallery = calculate()
    print(
        json.dumps(
            result, ensure_ascii=False, default=serial, indent=2, allow_nan=False
        )
    )
