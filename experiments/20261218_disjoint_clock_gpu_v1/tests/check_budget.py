"""Optional, generated data only. Use the actual four-way step and checkpoint schedule."""

import json
import runpy
import tempfile
import time
from pathlib import Path

import torch
from src.delivery import checkpoint, resume
from src.train import ARMS, CFG, Trial, fingerprint

g = Path(__file__).resolve().parents[1]
batch = runpy.run_path(str(g / "tests/test_contract.py"))["batch"]
torch.use_deterministic_algorithms(True)
(g / "runs").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=g / "runs") as work:
    tmp = Path(work)
    out = {}

    for seed in (42, 43):
        start = time.monotonic()
        t = Trial(seed, torch.device("cpu"))
        path = tmp / f"formal-budget-{seed}"
        u = None
        for i in range(CFG["steps"]):
            arrays = batch(56000 + seed * 5000 + i)
            t.advance(arrays)
            if i == 1992:
                assert u is not None
                u.advance(arrays)
                assert t.trace == u.trace and t.stream == u.stream
                assert all(
                    fingerprint(t.models[a]) == fingerprint(u.models[a]) for a in ARMS
                )
                t = u
            if t.i % 249 == 0:
                note = checkpoint(t, path, "synthetic")
                if t.i == 1992:
                    u = Trial(seed, torch.device("cpu"))
                    resume(u, path, "synthetic")
            if t.i % 996 == 0:
                print(seed, t.i, round(time.monotonic() - start, 2), flush=True)
        u = Trial(seed, torch.device("cpu"))
        resume(u, path, "synthetic")
        assert t.trace == u.trace and t.stream == u.stream and len(t.audit) == 17
        assert all(fingerprint(t.models[a]) == fingerprint(u.models[a]) for a in ARMS)
        assert all(
            st["step"].item() == 3984
            for opt in u.opt.values()
            for st in opt.state.values()
        )
        out[str(seed)] = dict(
            steps=t.i,
            checkpoint=note["step"],
            arms=list(ARMS),
            audits=[v["step"] for v in t.audit],
            parameters=sum(x.numel() for x in t.models["prior"].parameters()),
            equal_after_resume=True,
            generator="test_contract.batch(56000 + 5000 * seed + zero_based_step)",
            device="cpu",
            synthetic=True,
        )

print(json.dumps(out, indent=2))
