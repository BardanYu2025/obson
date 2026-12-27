"""No learned-source development or calibration scores. Only raw calibration controls."""

import hashlib
import numpy as np
import torch
from .identity import CFG
from .inference import matrices
from .rank import labels, fit, vectors, raw_x, D
from .readout import features, audit, apply, LEARNED
from .runtime import GIB, clock
from .trials import four_controls, locate


def calibrate_raw(panel, dev):
    q, _ = panel.arrays(panel.fit_rows)
    y = labels(q, dev)
    w, info = fit(vectors(raw_x(q, dev)), y)
    _, counts, _ = four_controls(panel, "calibration", w)
    print("Raw calibration control", counts, "fit", info, flush=True)
    if not info["converged"] or not counts["raw_ok"]:
        raise ValueError("Raw calibration failed. Stop, no plan or development run.")
    flat = np.ones((1, 512, 2))
    if locate(flat, np.array([[0, 63]])).any():
        raise ValueError("ties accepted")
    return dict(
        direction=w.cpu().tolist(),
        stats=info,
        counts=counts,
        labels_sha256=hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest(),
    )


def pilot(net, zero, panel, dev):
    torch.cuda.reset_peak_memory_stats(dev)
    n = CFG["panel_batch"]
    q, _ = panel.arrays(panel.rows["train"][: n * 7])
    w = torch.eye(512, 2, dtype=torch.float64, device=dev)
    samples = []
    for i in range(7):
        t = clock(dev)
        h, p, z, _fresh = features(net, zero, q[n * i : n * (i + 1)])
        scores = apply(h, {k: w for k in LEARNED}, p)
        elapsed = clock(dev) - t
        if i:
            samples.append(elapsed / n)
        if i == 0:
            errors = audit(z[:3], matrices(net), w)
            # Verify one record in a differently constituted batch. Compare prices
            # in the original log-bp units and serialized payload in relative norm.
            _, other, one, _single = features(net, zero, q[:1])
            diff = np.linalg.norm(z[0, 3:] - one[0, 3:]) / max(
                np.linalg.norm(z[0, 3:]), 1e-12
            )
            drift = float(abs(1e4 * np.log(other / p[:1])).max())
            if not (diff <= CFG["fp32_relative"] and drift <= CFG["drift_bp"]):
                raise ValueError("batch-dependent witness")
        del h, p, scores, z
    return dict(
        seconds_per_window=float(np.quantile(samples, 0.9)),
        times=samples,
        adjoint=errors,
        batch_relative=float(diff),
        batch_drift_bp=drift,
        peak=float(torch.cuda.max_memory_reserved(dev) / GIB),
    )


def capacity(dev, net, zero, panel):
    # Simultaneously allocate the five largest fit buffers. Artificial direction only.
    n = CFG["fit_windows"] * D
    torch.cuda.reset_peak_memory_stats(dev)
    data = [torch.empty((n, 512), device=dev, dtype=torch.float64) for _ in LEARNED]
    # Calibration peaks while holding buffers AND executing both parents.
    q, _ = panel.arrays(panel.rows["train"][: CFG["panel_batch"]])
    views, _, _, _ = features(net, zero, q)
    for dest, k in zip(data, LEARNED):
        dest[: len(q) * D] = vectors(views[k])
    del views
    g = torch.Generator(device=dev).manual_seed(77)
    x = data[0]
    x.normal_(generator=g)
    x /= x.norm(dim=1, keepdim=True).clamp_min_(1e-12)
    y = x[:, :2].sign()
    start = clock(dev)
    _, check = fit(x, y)
    elapsed = clock(dev) - start
    if not check["converged"]:
        raise ValueError("synthetic optimizer")
    return dict(
        fit_seconds=elapsed,
        fit_iterations=check["iterations"],
        peak=float(torch.cuda.max_memory_reserved(dev) / GIB),
    )


def estimate(design, pilots, measure):
    p = design["panels"]["development"]
    per = design["fit_count"] + p["n"] + 3 * p["mothers"]
    secs = sum(per * s["seconds_per_window"] for s in pilots.values())
    opt = (
        len(pilots)
        * len(LEARNED)
        * measure["fit_seconds"]
        * CFG["iterations"]
        / max(measure["fit_iterations"], 1)
    )
    return dict(
        windows_per_arm=per,
        forward_minutes=secs / 60,
        fit_minutes=opt / 60,
        external_reserve_minutes=20,
        guarded_minutes=1.35 * (secs + opt) / 60 + 12 + 20,
        measured_peak_gib=max(measure["peak"], *(p["peak"] for p in pilots.values())),
    )
