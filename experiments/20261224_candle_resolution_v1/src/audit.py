"""No real observations or weights. One job per specified cell."""

import sys
import time
import hashlib
import torch
from .identity import CFG, verify, emit
from .net import State
from .series import batch
from .measure import metrics, order


def digest(m, shared=False):
    d = hashlib.sha256()
    for name, p in m.named_parameters():
        if shared and (
            name == "p" or name.startswith(("v.", "u.")) or name.endswith(".basis")
        ):
            continue
        d.update(name.encode())
        d.update(p.detach().numpy().tobytes())
    return d.hexdigest()


def audit(arm, seed, rev):
    assert arm in CFG["arms"] and seed in CFG["seeds"]
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    m = State(arm)
    rec = dict(
        seed=seed,
        arm=arm,
        release_commit=rev,
        torch=torch.__version__,
        params=sum(p.numel() for p in m.parameters()),
        shared_init=digest(m, True),
        init=digest(m),
    )
    with torch.no_grad():
        rec["initial_order"] = order(m)
    gen = torch.Generator().manual_seed(110000 + seed)
    stream = hashlib.sha256()
    optim = torch.optim.AdamW(m.parameters(), lr=CFG["lr"], weight_decay=0.01)
    log = []
    total = 0
    for i in range(CFG["steps"]):
        x = batch(gen, i)
        stream.update(x.numpy().tobytes())
        optim.zero_grad(set_to_none=True)
        loss = m(x)
        assert torch.isfinite(loss)
        loss.backward()
        active = sum(p.numel() for p in m.parameters() if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        total += loss.item()
        if (i + 1) % 256 == 0:
            log.append(total / 256)
            print(seed, arm, i + 1, log[-1], time.monotonic() - start, flush=True)
            total = 0
    m.eval()
    rec.update(
        last=digest(m),
        steps=i + 1,
        active=active,
        data=stream.hexdigest(),
        loss=log,
        metrics=metrics(m),
    )
    with torch.no_grad():
        rec["final_order"] = order(m)
    rec["seconds"] = time.monotonic() - start
    emit(f"{arm}-{seed}.json", rec)


if __name__ == "__main__":
    audit(sys.argv[1], int(sys.argv[2]), verify())
