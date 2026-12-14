"""Counterfactual and paired audits. Never select training steps or feed targets to inference."""

import time

import numpy as np
import torch

from .common import DESIGN as D
from .geometry import SCALES, normalized
from .inference import features
from .loss import facts, structure, windows
from .train import feed


@torch.no_grad()
def isolation(net, sampler, device):
    net.eval()
    x, _ = windows(sampler.m, sampler.draw(1)[0][:2], device)
    z = feed(net, x, device)
    # Input A and B move in opposite directions under a permutation. Fixed suffixes are bit-identical.
    if not torch.isfinite(z).all() or z.shape != (4, 32, 256):
        raise ValueError("Bad embedding")
    for j, n in enumerate(SCALES):
        y = x.clone()
        if n < 512:
            y[:, :-n] = x.flip(0)[:, :-n]
            torch.testing.assert_close(
                z[:, j - 4], feed(net, y, device)[:, j - 4], atol=0, rtol=0
            )
        p = x[:, -n:]
        torch.testing.assert_close(
            normalized(p)[0], normalized(2 * p)[0], rtol=0, atol=0
        )
        # Same flattened batch layout as in the tree; score streaming-vs-batched deviations separately.
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            out = net.encoder.interval(p)
        similarity = torch.nn.functional.cosine_similarity(
            out[:, :192], z[:, j - 4, :192]
        )
        if not torch.isfinite(out).all() or not (similarity > 0.995).all():
            raise ValueError("Served suffix mismatch")
    return dict(
        prefix_excluded=True, scale_free_inputs=True, standalone_cosine_above=0.995
    )


@torch.no_grad()
def interventions(net, sampler, device):
    net.eval()
    x, _ = windows(sampler.m, sampler.draw(1)[0][:4], device)
    z = feed(net, x, device)

    def displacement(a, b):
        return (
            (
                1
                - torch.nn.functional.cosine_similarity(
                    a[:, -4:, :192], b[:, -4:, :192], dim=-1
                )
            )
            .mean(0)
            .tolist()
        )

    ablation = {}
    for t in (8, 128, 400):
        y = x.clone()
        y[:, 512 - t : 520 - t] = x[:, 511 - t : 512 - t, 3:4]
        ablation[str(t)] = displacement(z, feed(net, y, device))
    out = dict(
        scales=list(SCALES),
        one_bar_slide=displacement(*z.chunk(2)),
        flatten_eight_bars=ablation,
    )
    if net.encoder.ordered:
        try:
            net.encoder.ordered = False
            out["remove_evidence"] = displacement(z, feed(net, x, device))
        finally:
            net.encoder.ordered = True
    if device.type == "cuda":
        timings = []
        for i in range(33):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            feed(net, x[:1], device)
            torch.cuda.synchronize(device)
            if i:
                timings.append((time.perf_counter() - start) * 1.0e3)
        out["one_window_encoder_ms_p50_p95"] = np.quantile(
            timings, [0.5, 0.95]
        ).tolist()
    return out


@torch.no_grad()
def question_checks(net, market, rows, period, encoded, device):
    total = torch.zeros(5, device=device)
    for i in range(0, len(rows), 8):
        batch = rows[i : i + 8]
        x = features(market, batch, device)
        true = facts(x)
        z = torch.as_tensor(encoded[i : i + 8], device=device).float()
        shift = torch.as_tensor(
            np.roll(encoded, 1, axis=0)[i : i + 8], device=device
        ).float()

        def mae(root):
            y = net.decoder(z, root_only=root)[1][-1]
            return (y - (x - x[:, :1, :1]).float()).abs().mean()

        total += len(x) * torch.stack(
            [structure(net.direct(s), true) for s in (z, shift, torch.zeros_like(z))]
            + [mae(False), mae(True)]
        )
    return dict(
        zip(
            ("structure", "rotated", "empty", "price_mae_bp", "root_only_mae_bp"),
            (total / len(rows)).tolist(),
            strict=True,
        )
    )


def paired_summary(scores, semantics, answers, identities):
    from .evaluate import full_ranges, primary_verdict, shared_scope
    from .transfer import compare

    result = dict(stage="development only", eligible={}, comparisons={})
    if len(identities) != 4 or len(set(identities.values())) != 1:
        raise ValueError("Unpaired data streams")
    for arm in D["arms"]:
        group = [scores[f"{arm}-{s}"] for s in D["seeds"]]
        scope = shared_scope(group)
        entry = dict(
            history=primary_verdict(group), scope=scope, full=full_ranges(scope)
        )
        for key, sh in [("search", "shifted"), ("probe", "probe_shifted")]:
            checks = [semantics[f"{arm}-{s}"]["comparisons"] for s in D["seeds"]]
            if any(not c[k]["support"] for c in checks for k in [key, sh]):
                entry[key] = "insufficient_support"
            else:
                passed = all(
                    c[key]["gain"] >= 0.05
                    and c[key]["lower95"] > 0
                    and c[sh]["gain"] >= 0.02
                    and c[sh]["lower95"] > 0
                    for c in checks
                )
                entry[key] = "passed" if passed else "not_passed"
        entry["simultaneous"] = all(
            entry[k] == "passed" for k in ("search", "probe")
        ) and all(c[k]["lower975"] > 0 for c in checks for k in ("search", "probe"))
        result["eligible"][arm] = entry
    supported = result["eligible"]["event"]["search"] != "insufficient_support"
    for seed in D["seeds"]:
        a, b = [f"{arm}-{seed}" for arm in ("rank", "event")]
        left, right = answers[a], answers[b]
        for k in (
            "query",
            "bank",
            "label",
            "block",
            "training_indices",
            "search_ref",
            "initial_rank",
            "probe_ref",
            "probe_label",
            "probe_block",
            "probe_query",
            "probe_train",
            "repeat_label",
            "repeat_block",
            "repeat_query",
            "repeat_train",
        ):
            if not np.array_equal(left[k], right[k]):
                raise ValueError("Unpaired transfer panel: " + k)
        pair = {
            "search": compare(
                right["search"], left["search"], left["label"], left["block"], True
            )
        }
        for key in ("probe", "repeat"):
            pair[key] = compare(
                right[key], left[key], left[key + "_label"], left[key + "_block"]
            )
        cells = [scores[j]["1"]["bands"]["65-256"] for j in (a, b)]
        ok = all(
            c.get("turn_available") and c["status"] == "scored" for c in cells
        ) and all(v["support"] for v in pair.values())
        supported &= ok
        if ok:
            control, ordered = [c["metrics"] for c in cells]
            guard = all(
                ordered[k + "_mae_bp"] <= 1.05 * control[k + "_mae_bp"]
                for k in ("price", "upper", "lower")
            ) and all(
                ordered[k + "_recall"] >= control[k + "_recall"] - 0.02
                for k in ("peak", "valley")
            )
            pair["history_protected"] = bool(guard)
            pair["pass"] = bool(
                guard
                and pair["probe"]["gain"] >= -0.02
                and pair["repeat"]["gain"] >= -0.02
                and pair["search"]["gain"] >= 0.02
                and pair["search"]["lower95"] > 0
            )
        result["comparisons"][str(seed)] = pair
    result["search_gain"] = (
        "insufficient_support"
        if not supported
        else "passed"
        if result["eligible"]["event"]["search"] == "passed"
        and all(p["pass"] for p in result["comparisons"].values())
        else "not_passed"
    )
    reverse = [
        semantics[f"event-{s}"]["comparisons"]["reversed_evidence"] for s in D["seeds"]
    ]
    result["direction_sensitive"] = all(
        c["support"] and c["lower95"] > 0 for c in reverse
    )
    from .challenges import paired

    result["search_beats_initial"] = all(
        semantics[f"event-{s}"]["comparisons"]["initial"].get("lower95", -1) > 0
        and semantics[f"event-{s}"]["comparisons"]["initial"]["gain"] >= 0.02
        for s in D["seeds"]
    )
    result["process"] = paired(answers, semantics, result["comparisons"])
    result["exposure"] = next(iter(identities.values()))
    return result
