"""Read-only replay of the interrupted predecessor. Never imports predecessor code."""

from contextlib import contextmanager
import fcntl
import hashlib
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from .identity import read, check, save, digest, stamp
from .model import Block, observe_path, legacy_directed, directed
from .train import initialize, backward, update, fingerprint, rate
from .storage import resume
from .batches import epoch

OLD_RELEASE = "0d623e542895f1bdbd6d12ac96a8fe4957677feb819c2b6ae95d454bab5b5053"
OLD_COMMIT = "203befb6103a17063b75da94b581bd510ed52bc4"
# Reference points printed by the operator's previous 873 A run.
REFERENCE = {
    544: [
        0.4785822331905365,
        0.12815074622631073,
        1.445686936378479,
        5.780691146850586,
    ],
    576: [0.33160141110420227, 0.1901034116744995, 3.149353504180908, 8.77177906036377],
    608: [
        0.24994564056396484,
        0.08664236217737198,
        3.230090856552124,
        9.616372108459473,
    ],
    640: [
        0.7395026683807373,
        0.13282249867916107,
        3.3380019664764404,
        11.392340660095215,
    ],
    672: [
        0.15778157114982605,
        0.095476895570755,
        1.8234977722167969,
        6.015658855438232,
    ],
    704: [
        0.32128530740737915,
        0.10439088940620422,
        1.6189099550247192,
        3.8020083904266357,
    ],
}


def finite(t):
    return bool(torch.isfinite(t).all())


def scalar(t):
    x = float(t.detach())
    return x if math.isfinite(x) else None


class Observe:
    def __init__(self, old):
        self.old = old
        self.records = []
        self.name = "unknown"
        self.micro = 0

    def attach(self, net):
        def at(name):
            def hook(module, args):
                self.name = name
                if name == "encoder.0":
                    self.micro += 1

            return hook

        return [
            m.register_forward_pre_hook(at(n))
            for n, m in net.named_modules()
            if isinstance(m, Block)
        ]

    def __call__(self, s, mask, direction):
        # Isolate the input derivative of this particular path. Direct attention
        # and the opposite path share the original scores but not this view.
        view = s.view_as(s)
        z = (legacy_directed if self.old else directed)(view, mask)
        row = dict(
            layer=self.name,
            micro=self.micro,
            direction=direction,
            width=s.shape[-1],
            input_finite=finite(view),
            output_finite=finite(z),
        )
        if s.shape[-1] >= 3 and row["input_finite"]:
            with torch.no_grad():
                hi = s.masked_fill(~mask[0], -torch.inf).amax(-1)[..., :-2]
                span = hi - s.diagonal(offset=1, dim1=-2, dim2=-1)[..., :-1]
                row["max_shift_gap"] = scalar(span.max())
                row["batch_head_query"] = list(
                    map(int, np.unravel_index(int(span.argmax()), tuple(span.shape)))
                )

        def hook(key):
            def log(g):
                row[key] = finite(g)

            return log

        z.register_hook(hook("upstream_finite"))
        view.register_hook(hook("input_gradient_finite"))
        self.records.append(row)
        return z

    def summary(self):
        events = [
            r
            for r in self.records
            if r["input_finite"]
            and (
                not r["output_finite"]
                or (
                    r.get("upstream_finite")
                    and not r.get("input_gradient_finite", True)
                )
            )
        ]
        return dict(
            calls=len(self.records),
            local_failures=len(events),
            largest_gap=max(
                (r.get("max_shift_gap") or 0 for r in self.records), default=0
            ),
            path_evidence=events[:8],
        )


@contextmanager
def inspect_paths(net, callback):
    handles = callback.attach(net) if isinstance(callback, Observe) else []
    token = observe_path.set(callback)
    try:
        yield
    finally:
        observe_path.reset(token)
        for h in handles:
            h.remove()


def diagnose(net, data, rows, budget, old):
    observer = Observe(old)
    with inspect_paths(net, observer):
        loss = backward(net, data, rows, budget)
    # An FP32 norm may overflow even with all finite components. Distinguish
    # this explicitly, never use an alternative norm for an optimizer step.
    bad = []
    norms = []
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.grad is None or not finite(p.grad):
                bad.append(name)
            else:
                norms.append(p.grad.norm(dtype=torch.float64))
    return dict(
        **observer.summary(),
        bad_parameter_count=len(bad),
        first_bad=bad[:12],
        loss=[scalar(x) for x in loss],
        finite_component_norm=scalar(torch.stack(norms).norm()) if norms else None,
        address=hashlib.sha256(rows.astype("<i8", copy=False).tobytes()).hexdigest(),
        windows=len(rows),
        bars=int(rows[:, 1].sum()),
    )


def legacy_scores(s, mask, direction):
    return legacy_directed(s, mask)


def replay(net, opt, data, order, budget, file, report):
    log = {}
    error = None
    with inspect_paths(net, legacy_scores):
        for step in range(513, 737):
            rows = order[step - 1]
            try:
                item = update(net, opt, data, rows, budget, step)
            except RuntimeError as exc:
                if "non-finite" not in str(exc):
                    raise
                error = str(exc)
                break
            if step in REFERENCE:
                values = item["loss"] + item["gradient"]
                log[str(step)] = dict(
                    measured=values,
                    match=bool(
                        np.allclose(values, REFERENCE[step], rtol=1e-5, atol=1e-7)
                    ),
                )
                print("Original trajectory", step, log[str(step)], flush=True)
    report.update(
        reference=log,
        failed_step=step if error else None,
        error=error,
        match=len(log) == len(REFERENCE) and all(r["match"] for r in log.values()),
    )
    save(file, report)
    if error is None:
        raise RuntimeError(
            "Old failure did not reproduce through step 736. Inspect incident.json. No formal plan."
        )
    assert all(int(v["step"].item()) == step - 1 for v in opt["price"].state.values())
    report["weights_before"] = fingerprint(net)
    report["old"] = diagnose(net, data, rows, budget, True)
    save(file, report)
    print("Old failure", step, report["old"], flush=True)
    report["patched"] = diagnose(net, data, rows, budget, False)
    save(file, report)
    print("Same-step corrected arithmetic", report["patched"], flush=True)
    assert (
        report["weights_before"] == fingerprint(net)
        and report["old"]["address"] == report["patched"]["address"]
    )
    if not (
        report["match"]
        and 705 <= step <= 736
        and report["old"]["local_failures"]
        and report["old"]["bad_parameter_count"]
        and not report["patched"]["bad_parameter_count"]
        and not report["patched"]["local_failures"]
        and None not in report["patched"]["loss"]
    ):
        raise RuntimeError(
            "Cannot attribute the interruption to the path calculation. Inspect incident.json. No formal plan."
        )
    # Continue only this disposable copy through the first later checkpoint.
    for k in range(step, 769):
        row = update(net, opt, data, order[k - 1], budget, k)
        if k == step:
            report["fixed_step"] = row
    report.update(passed=True, last=row)
    save(file, report)
    print(
        "Incident verified. Original failed at",
        step,
        "same input passed, disposable replay through 768. No formal updates.",
        flush=True,
    )


def incident(work, data, dev, ident, orders):
    root = Path(
        os.environ.get("BABEL_INCIDENT", work.parent / "babel-write-start-v1")
    ).resolve()
    if root == work.resolve() or not (root / "seed-873-A/latest.json").is_file():
        raise FileNotFoundError(
            f"Expected unmodified failed run {root} with 873-A step 512. Preserve both directories."
        )
    file = work / "incident.json"
    with (root / "owner.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        plan_file = root / "plan.json"
        check(plan_file, read(root / "plan-receipt.json"))
        plan = read(plan_file)
        assert plan["ident"] == dict(ident, release=OLD_RELEASE, commit=OLD_COMMIT)
        assert plan["orders"] == orders and plan["budget"] == 16384
        folder = root / "seed-873-A"
        rec = read(folder / "latest.json")
        assert rec["step"] == 512
        key = digest([plan, 873, "A"])
        print(
            "Verifying read-only predecessor and reproducing 873 A from step 512",
            flush=True,
        )
        net, opt = initialize(873, dev)
        step, history = resume(folder, net, opt, 873, key)
        assert step == 512
        order = epoch(data, 873, 0)
        for k, item in enumerate(history, 1):
            assert item["step"] == k and item["lr"] == rate(k)
            assert (
                item["address"]
                == hashlib.sha256(
                    order[k - 1].astype("<i8", copy=False).tobytes()
                ).hexdigest()
            )
        report = dict(
            passed=False,
            started=time.time(),
            seed=873,
            arm="A",
            step=step,
            original_checkpoint=rec["stamp"],
            prior_key=key,
            prior_plan=stamp(plan_file),
            release=ident["release"],
        )
        save(file, report)
        replay(net, opt, data, order, plan["budget"], file, report)
    return stamp(file)
