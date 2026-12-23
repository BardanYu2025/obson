"""Check the actual finite four-direction witness, independent of the nonlinear price inverse."""

from .interaction import move
from .frame import witness
from .identity import CFG
import numpy as np


def protected(stress):
    # Two history values plus a zero reference. At least one has absolute response >= gap/2.
    # In this stress panel the head dimension is 2.
    return all(
        t["gap"] > 0 and t["past_update"] >= (t["gap"] / 2) ** 2 / (8 * 9**1.5)
        for t in stress["saturation"]
    )


def readback(seed, mode, cap=512):
    assert cap >= 4
    p, v = witness(seed, cap, CFG["width"] if cap == 512 else cap * 8)
    scores = []
    control = []
    for a in (-1.0, 1.0):
        for b in (-1.0, 1.0):
            x = np.zeros((cap, 4))
            x[0, 1], x[1, 1] = a, -a
            x[-1, :2] = (1.0, b)
            for spike in (0.0, 4.0):
                x[cap // 2, 0] = spike
                # Projection for the first coordinate of row one minus row two.
                probe = (p[cap - 1] - p[cap - 2]) * v[:, 0]
                active = move(x, mode)

                def answer(y):
                    m = np.einsum("rk,rk->r", p.T @ y[::-1], v)
                    return float(
                        a * b * (m.astype(np.float32).astype(np.float64) @ probe)
                    )

                scores.append(answer(active))
                control.append(abs(answer(x)))
    return dict(
        seed=seed,
        min_margin=min(scores),
        max_margin=max(scores),
        all_manual_deactivated=sum(e > 1e-6 for e in control),
        control_max=max(control),
    )
