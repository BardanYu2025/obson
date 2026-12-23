"""One bounded localization. No training variant or readout tuning."""

import hashlib
import json
import sys
import time
import torch
from .identity import ROOT, CFG, read, verify, emit
from .exchange import pack, slots, labels
from .probes import score, probes
from .replay import start, restore, fingerprint


def hash_tensor(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def data():
    a, b = pack(0), pack(1)
    assert not set(map(tuple, slots(0).tolist())) & set(map(tuple, slots(1).tolist()))
    return {k: (*a[k], *b[k]) for k in a}


@torch.no_grad()
def capture(net, x):
    table = []
    written = []

    def before(module, args, out):
        table.append(out.flatten(1).clone())

    def after(module, args):
        written.append(args[0].flip(1).flatten(1).clone())

    hooks = [
        net.path.register_forward_hook(before),
        net.v.register_forward_pre_hook(after),
    ]
    try:
        z = torch.cat([net.encode(row) for row in x.split(32)]).clone().contiguous()
    finally:
        for hook in hooks:
            hook.remove()
    assert z.shape == (len(x), 4096)
    # No calibration labels, paired row metadata, or encoder activations supplied for decoding.
    out = torch.cat([net.decode(row) for row in z.split(32)])
    return {
        "before": torch.cat(table),
        "after": torch.cat(written),
        "state": z[:, 2:],
    }, out


def assess(net, panel):
    net.eval().requires_grad_(False)
    summary = {}
    for name, (a, y, b, t) in panel.items():
        width = 4 if name == "context" else 2
        fit, _ = capture(net, a)
        test, out = capture(net, b)
        items = {k: probes(fit[k], test[k], y, t, width, k == "state") for k in fit}
        items["decoded"] = score(labels(out), t, width)
        # Also require the actual positions of both extreme bars.
        exact = (
            (out[:, :, 1].argmax(1) == b[:, :, 1].argmax(1))
            & (out[:, :, 2].argmin(1) == b[:, :, 2].argmin(1))
            & (labels(out) != 0)
        )
        items["both_positions"] = score(exact.float() * t, t, width)
        items["price_mae"] = float((b - out).abs().flatten(1)[:, 1:].mean())
        items["input_sha"] = hash_tensor(b)
        items["fit_sha"] = hash_tensor(a)
        summary[name] = items
    return summary


def replay(seed, arm):
    rev = verify()
    start_time = time.monotonic()
    assert seed in CFG["seeds"] and arm in CFG["arms"]
    assert CFG["no_real_data"] and not CFG["cuda"]
    net, receipt = restore(seed, arm)
    print(seed, arm, "reproduced exact parameters and batches", flush=True)
    panel = data()
    final = assess(net, panel)
    assert fingerprint(net) == receipt["end"]
    random = None
    if arm == "stop":
        new = start(seed)
        assert (
            fingerprint(new)
            == read(ROOT / "configs/parents.json")["records"][f"stop-{seed}"]["start"]
        )
        random = assess(new, panel)
    emit(
        f"{arm}-{seed}.json",
        dict(
            commit=rev,
            seed=seed,
            arm=arm,
            receipt=receipt,
            final=final,
            initial=random,
            seconds=time.monotonic() - start_time,
        ),
    )
    c = final["context"]
    print(
        seed,
        arm,
        c["state"]["linear"]["complete"],
        c["state"]["quadratic"]["complete"],
        c["decoded"]["complete"],
        flush=True,
    )


def judge(init, price):
    u = init["context"]["state"]["linear"]
    v = price["context"]["state"]["linear"]
    return dict(
        complete=v["complete"] >= CFG["minimum_complete"],
        improvement=v["complete"] - u["complete"] >= CFG["minimum_gain"],
        single=v["single"] >= CFG["minimum_single"],
        recover=price["context"]["both_positions"]["complete"] >= CFG["min_recover"],
    )


def finish():
    rev = verify()
    parents = read(ROOT / "configs/parents.json")
    controls = {}
    for name, (a, y, b, t) in data().items():
        w = 4 if name == "context" else 2
        checks = {}
        for length in [8, 32]:
            u, v = a[:, -length:].flatten(1), b[:, -length:].flatten(1)
            checks[str(length)] = probes(u, v, y, t, w, True)
        checks["oracle"] = score(labels(b), t, w)
        assert (
            checks["oracle"]["complete"] == 1 and checks["8"]["linear"]["complete"] == 0
        )
        if w == 4:
            assert checks["32"]["linear"]["complete"] == 0
            assert checks["32"]["interaction_fraction"] < 1e-12
        controls[name] = dict(
            readouts=checks, input_sha=hash_tensor(b), fit_sha=hash_tensor(a)
        )
    decisions = {}
    for seed in CFG["seeds"]:
        p = {}
        for arm in CFG["arms"]:
            name = f"{arm}-{seed}"
            r = read(ROOT / "reports/20261223_cpu" / f"{name}.json")
            assert (r["seed"], r["arm"], r["commit"]) == (seed, arm, rev)
            assert all(
                r["receipt"][k] == parents["records"][name][k]
                for k in ["end", "updates", "exposure"]
            )
            p[arm] = r["final"]
            if arm == "stop":
                p["initial"] = r["initial"]
        for r in p.values():
            assert all(
                all(r[k][h] == u[h] for h in ["input_sha", "fit_sha"])
                for k, u in controls.items()
            )
        decisions[str(seed)] = judge(p["initial"], p["stop"])
    result = dict(
        commit=rev,
        checks=decisions,
        controls=controls,
        source=parents["source"],
        eligible=all(all(r.values()) for r in decisions.values()),
        synthetic_updates=4 * CFG["steps"],
        real_weight_updates=0,
        gpu=False,
        market_network=False,
        launch=False,
        promotion=False,
    )
    emit("decision.json", result)
    print(json.dumps(decisions))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:] == ["decide"]:
        finish()
    else:
        replay(int(sys.argv[1]), sys.argv[2])
