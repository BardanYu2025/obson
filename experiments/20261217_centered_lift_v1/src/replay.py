"""Recover prior synthetic state by replaying the sealed training stream."""

import copy
import hashlib
import io
import time

import numpy as np
import torch

from .lift import Screen
from .synthetic import train_batch

WEIGHTS = (0.1, 0.25, 0.5, 1.0, 1.0, 1.0)
STEPS = 400
BATCH = 16
EPISODES = 384


def fingerprint(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def audit(m, losses):
    p = list(m.memory.parameters())
    g = torch.stack(
        [
            torch.cat(
                [v.flatten() for v in torch.autograd.grad(term, p, retain_graph=True)]
            )
            for term in losses
        ]
    )
    g = g * g.new_tensor(WEIGHTS)[:, None]
    norm = g.norm(dim=1)
    if not torch.isfinite(g).all() or (norm <= 0).any():
        raise ValueError("an encoder gradient is invalid")
    h = g / norm[:, None]
    return dict(
        weighted=norm.tolist(),
        cosine=(h @ h.T).tolist(),
        ratio=float(g.sum(0).norm() / norm.sum()),
    )


def trial(init, kind, folder, seed):
    m = copy.deepcopy(init)
    initial = fingerprint(m)
    optim = torch.optim.AdamW(
        m.parameters(), lr=0.002, weight_decay=0.01, foreach=False
    )
    rng = np.random.default_rng(8870)
    log = []
    checks = []
    stream = hashlib.sha256()
    start = time.perf_counter()
    for step in range(STEPS):
        prev, x, choose, shared, noise = train_batch(rng, BATCH)
        for item in (prev, x, choose, shared, noise):
            stream.update(item.numpy().tobytes())
        shared = torch.zeros_like(shared)
        optim.zero_grad(set_to_none=True)
        losses = m.losses(prev, x, choose, shared, noise)
        if not torch.isfinite(losses).all():
            raise ArithmeticError("nonfinite losses")
        if step in (0, 199, STEPS - 1):
            checks.append(dict(step=step + 1, **audit(m, losses)))
        (losses @ losses.new_tensor(WEIGHTS)).backward()
        grad = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        optim.step()
        log.append([*losses.detach().tolist(), float(grad)])
    took = time.perf_counter() - start
    # Clean re-instantiation with an in-memory, self-produced state.
    buffer = io.BytesIO()
    torch.save(m.state_dict(), buffer)
    buffer.seek(0)
    fresh = Screen(init.symmetry)
    fresh.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
    if fingerprint(m) != fingerprint(fresh):
        raise ValueError("restore")
    np.save(folder / f"{kind}-{seed}.npy", np.asarray(log), allow_pickle=False)
    return fresh.memory.eval(), dict(
        gradient_checks=checks,
        init=initial,
        exposure=stream.hexdigest(),
        final=fingerprint(fresh),
        seconds=took,
    )
