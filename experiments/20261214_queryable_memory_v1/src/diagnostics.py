"""Contracts checked before selection. Price and QA decoders never supply retrieval keys."""

import numpy as np
import torch

from .loss import batch, direct, question_loss, view
from .model import scale_view
from .topics import SCALES


@torch.no_grad()
def isolation(net, sampler, device):
    addresses, _ = sampler.draw(129)
    b = batch(sampler.m, addresses[:2], 1, device)
    x, t, p = b["x"], b["time"], b["period"]
    old = net.training
    net.eval()
    out = {}
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        z = net.encoder(x, t, p)
        other = net.encoder(x.flip(0), t.flip(0), p.flip(0)).flip(0)
        # Top-k routing must not depend on neighboring examples.
        torch.testing.assert_close(z, other, atol=0.002, rtol=0.002)
        out["batch_max_abs"] = float((z - other).abs().max())
        for i, n in enumerate(SCALES):
            changed = x.clone()
            changed[:, : 512 - n] = 0
            changed[:, 512 - n, 3:] = 1
            h = net.encoder.branch(changed, t, p, n)[1]
            torch.testing.assert_close(z[:, 28 + i], h[:, 0], rtol=0, atol=0)
            out[str(n)] = True
    net.train(old)
    return out


@torch.no_grad()
def interventions(net, sampler, device):
    rows, _ = sampler.draw(65)
    b = batch(sampler.m, rows[:4], 5, device)
    x, t, p = b["x"], b["time"], b["period"]
    routers = net.routers()
    for r in routers:
        r.trace.clear()
        r.observe = True

    def encode(raw):
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            return net.encoder(raw, t, p)

    z = encode(x)
    shifted = x.clone()
    shifted[:, 490, 0] += 0.001
    delta = encode(shifted) - z
    result = {
        "small_change_row_l2": delta.norm(dim=-1).mean(0).tolist(),
        "route_churn": [],
    }
    for r in routers:
        r.observe = False
        result["route_churn"].append(
            [
                float((a.sort(-1).values != b.sort(-1).values).any(-1).float().mean())
                for a, b in zip(r.trace[:4], r.trace[4:])
            ]
        )
        r.trace.clear()
    masked = x.clone()
    masked[:, 480:488, :5] = 0
    masked[:, 488, 3:5] = 0
    hidden = encode(masked)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        result["mask_direct_change"] = float(
            (net.direct(hidden) - net.direct(z)).abs().mean()
        )
    g = scale_view(z[:, 28:])
    a, d = z.chunk(2, 0)
    result["rolling_delta_norm"] = (d - a).flatten(1).norm(dim=1).tolist()
    result["shape_cosine_rolling"] = (
        (g[:4, :, :192] * g[4:, :, :192]).sum(-1).mean(0).tolist()
    )
    return result


@torch.no_grad()
def question_checks(net, market, rows, period, encoded, device):
    """Ask the same questions of the right, mismatched and empty memory."""
    cases = {
        "state": encoded,
        "rotated": np.roll(encoded, 1, axis=0),
        "empty": np.zeros_like(encoded),
    }
    totals = {k: torch.zeros(4, device=device) for k in cases}
    for i in range(0, len(rows), 16):
        raw = np.stack([market.get(a, 512) for a in rows[i : i + 16]])
        d = view(raw, np.full(len(raw), period), period * 10000 + i, device)
        for k, v in cases.items():
            z = torch.as_tensor(v[i : i + 16], device=device).float()
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                output = net.questions(z, d["questions"], d["kind"])
                y = net.direct(z)
            numeric, location, draw, _ = question_loss(
                output, d["path"], d["questions"]
            )
            totals[k] += torch.stack(
                [direct(y, d["direct"]), numeric, location, draw]
            ).sum(1)
    return {
        k: dict(
            zip(
                ["linear", "interval", "location", "drawdown_consistency"],
                (v / len(rows)).tolist(),
            )
        )
        for k, v in totals.items()
    }


def paired_summary(scores, semantics, answers, identities):
    from .evaluate import primary_verdict, shared_scope
    from .transfer import compare

    result = {"stage": "development only", "eligible": {}, "comparisons": {}}
    for arm in ("dense", "moe"):
        group = [scores[f"{arm}-{s}"] for s in (42, 43)]
        entry = {"history": primary_verdict(group), "scope": shared_scope(group)}
        for key in ("search", "probe"):
            checks = [semantics[f"{arm}-{s}"]["comparisons"][key] for s in (42, 43)]
            entry[key] = (
                "insufficient_support"
                if not all(c["support"] for c in checks)
                else "passed"
                if all(c["gain"] >= 0.05 and c["lower95"] > 0 for c in checks)
                else "not_passed"
            )
        entry["simultaneous"] = all(
            entry[k] == "passed"
            and all(
                semantics[f"{arm}-{s}"]["comparisons"][k]["lower975"] > 0
                for s in (42, 43)
            )
            for k in ("probe", "search")
        )
        result["eligible"][arm] = entry
    if len(set(identities.values())) != 1:
        raise ValueError("Training addresses differ")
    supported = True
    for seed in (42, 43):
        a, b = [f"{arm}-{seed}" for arm in ("dense", "moe")]
        left, right = answers[a], answers[b]
        for k in (
            "query",
            "bank",
            "label",
            "block",
            "training_indices",
            "search_ref",
            "probe_ref",
        ):
            if not np.array_equal(left[k], right[k]):
                raise ValueError("Unpaired transfer panel")
        pair = {
            k: compare(right[k], left[k], left["label"], left["block"])
            for k in ("search", "probe")
        }
        cells = [scores[j]["1"]["bands"]["65-256"] for j in (a, b)]
        ok = all(
            c.get("turn_available") and c["status"] == "scored" for c in cells
        ) and all(pair[k]["support"] for k in ("search", "probe"))
        supported &= ok
        if ok:
            dense, moe = [c["metrics"] for c in cells]
            guard = moe["price_mae_bp"] <= 1.05 * dense["price_mae_bp"] and all(
                moe[k + "_recall"] >= dense[k + "_recall"] - 0.02
                for k in ("peak", "valley")
            )
            pair["history_protected"] = bool(guard)
            pair["pass"] = bool(
                guard
                and pair["probe"]["gain"] >= -0.02
                and pair["search"]["gain"] >= 0.02
                and pair["search"]["lower95"] > 0
            )
        result["comparisons"][str(seed)] = pair
    result["moe_gain"] = (
        "insufficient_support"
        if not supported
        else "passed"
        if result["eligible"]["moe"]["search"] == "passed"
        and all(p["pass"] for p in result["comparisons"].values())
        else "not_passed"
    )
    result["exposure"] = next(iter(identities.values()))
    return result
