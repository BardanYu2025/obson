"""Reconstitute the previously reviewed artificial parameters, refusing any mismatch."""

import hashlib
import torch
from .net import State
from .series import batch, targets
from .identity import ROOT, read, CFG


def start(seed):
    torch.manual_seed(seed)
    return State()


def fingerprint(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def losses(model, x, scale, send):
    p, r = model(x, send)
    a = (p - x).abs().flatten(1)[:, 1:].mean()
    b = ((r - targets(x, CFG["spans"])) / scale).square().sum(1).mean() / len(
        CFG["spans"]
    )
    return a, b


def optimizers(net):
    ordinary, wide = [], []
    for name, p in net.named_parameters():
        if name.startswith("questions."):
            continue
        (wide if name.startswith("u.") else ordinary).append(p)
    opts = [
        torch.optim.AdamW(
            [
                dict(params=ordinary, lr=CFG["main_lr"]),
                dict(params=wide, lr=CFG["wide_lr"]),
            ],
            weight_decay=CFG["decay"],
        ),
        torch.optim.AdamW(
            net.questions.parameters(), lr=CFG["wide_lr"], weight_decay=CFG["decay"]
        ),
    ]
    return opts


def restore(seed, arm):
    parents = read(ROOT / "configs/parents.json")
    expected = parents["records"][f"{arm}-{seed}"]
    assert str(torch.__version__) == expected["torch_version"]
    model = start(seed)
    assert fingerprint(model) == expected["start"]
    assert sum(p.numel() for p in model.parameters()) == expected["parameters"]
    scale = torch.tensor(parents["scale"])
    lam = parents["weight"]
    opt = optimizers(model)
    stream = hashlib.sha256()
    for k in range(1, CFG["steps"] + 1):
        x = batch(seed, k)
        stream.update(x.numpy().tobytes())
        for o in opt:
            o.zero_grad(set_to_none=True)
        a, b = losses(model, x, scale, arm == "send")
        (a + lam * b).backward()
        for o in opt:
            torch.nn.utils.clip_grad_norm_(
                [p for g in o.param_groups for p in g["params"]],
                1.0,
                error_if_nonfinite=True,
            )
            o.step()

    end = fingerprint(model)
    assert end == expected["end"]
    assert stream.hexdigest() == expected["exposure"]
    assert k == expected["updates"]
    return model, dict(exposure=stream.hexdigest(), end=end, updates=k)
