"""Optional synthetic, order-reversal and unclipped VJP audit. No weights or files read from outside the package."""

import copy
import runpy
from pathlib import Path
from unittest.mock import patch

import torch
from src.core import WEIGHT, prepare
from src.identity import CFG
from src.train import ARMS, Trial, fingerprint, update

g = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
batch = runpy.run_path(str(g / "tests/test_contract.py"))["batch"]
cpu = torch.device("cpu")
out = {}
for seed in CFG["seeds"]:
    t = Trial(seed, cpu)
    dummy = Trial(seed, cpu)
    weights = torch.tensor(WEIGHT)
    for i in range(12):
        inputs = batch(seed * 200 + i)
        b = prepare(tuple(torch.as_tensor(v) for v in inputs))
        if i in (0, 5, 11):
            net = copy.deepcopy(t.models["disjoint"])
            terms = {k: net.objective(b, k) for k in ARMS}
            assert torch.equal(terms["disjoint"], terms["stop"])
            assert all(
                torch.equal(a[[0, 1, 2, 4, 5, 7]], terms["prior"][[0, 1, 2, 4, 5, 7]])
                for a in terms.values()
            )
            jac = {}
            for k, v in terms.items():
                w = weights.clone()
                if k == "stop":
                    w[[3, 6]] = 0
                jac[k] = torch.autograd.grad(v, tuple(net.parameters()), w)
            for k in ARMS:
                x = copy.deepcopy(net)
                opt = torch.optim.AdamW(
                    x.parameters(),
                    lr=CFG["lr"],
                    weight_decay=CFG["decay"],
                    foreach=False,
                )
                with patch(
                    "torch.nn.utils.clip_grad_norm_",
                    lambda ps, *a, **kw: torch.tensor(0.0),
                ):
                    update(x, opt, b, k, False)
                for param, v in zip(x.parameters(), jac[k], strict=True):
                    assert torch.equal(v, param.grad), (i, k)
            assert any(
                not torch.equal(x, y)
                for x, y in zip(jac["disjoint"], jac["stop"], strict=True)
            )
        t.advance(inputs)
        for k in reversed(ARMS):
            update(dummy.models[k], dummy.opt[k], b, k, i == 0)
        for k in ARMS:
            assert fingerprint(t.models[k]) == fingerprint(dummy.models[k])
            for q, v in zip(
                t.opt[k].state.values(), dummy.opt[k].state.values(), strict=True
            ):
                assert all(torch.equal(q[name], v[name]) for name in q)
    out[str(seed)] = {
        "reversed_updates": t.i,
        "tensors": len(list(net.parameters())),
        "gradient_checks": 3,
        "initial": t.init,
    }
print(out)
