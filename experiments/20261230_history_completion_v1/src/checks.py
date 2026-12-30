"""Closed form stress cases. No market input or trained parameters."""

import json
import numpy as np
from screen import COLS, layout, test_batch, utility, weights


def artificial(h, kind):
    holes, sides = layout(h)
    x = np.zeros((18, 512, 4))
    x[:, :, 1], x[:, :, 2] = 0.1, -0.1
    a = np.array([-1.0, 1.0] + [-1.0, 1.0] * 8)
    b = np.tile([1.0, 1.0, -1.0, -1.0], 4)
    # Only the far history carries the code for a. Recent quotes and endpoints coincide.
    x[:, sides[:, :, :-8]] += 2 * a[:, None, None, None, None]
    Y = np.pi * (np.arange(h) + 0.5) / h
    for j in range(18):
        k = a[j]
        if kind == "independent" and j >= 2:
            k = b[j - 2]
        if kind == "scale":
            u = np.sin(Y) * (10 if k > 0 else 1)
        elif kind == "signed":
            u = k * np.sin(Y)
        else:
            u = np.sin(Y * (1 if k > 0 else 2))
        x[j, holes] = u[None, :, None]
    return x[None]


def observations():
    out = {}
    for h in (8, 32, 128):
        out[h] = {}
        for k in ("shape", "signed", "scale", "independent"):
            p = test_batch(artificial(h, k), h)
            out[h][k] = {
                m: dict(
                    alignment=float(p[m, "context"][0, 0]),
                    skill=float(p[m, "context"][0, 1]),
                    near_only=float(p[m, "near"][0, 1]),
                )
                for m in COLS
            }
    return out


def algebra():
    # A single joint vector can preserve all synthetic coordinates after an invertible rescaling.
    rng = np.random.default_rng(193)
    u = rng.normal(size=(10, 4093))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    x = rng.normal(size=(10, 4093)).astype("f4")

    def apply(x, a):
        return x + np.expm1(a) * (x @ u[0])[:, None] * u[0]

    z = apply(x, np.log(2.0)).astype("f4")
    rec = apply(z, -np.log(2.0)).astype("f4")
    g = rng.normal(size=(3, 18, 10))
    gram = g @ g.transpose(0, 2, 1)
    logits = np.zeros((3, 2, 16))
    w = weights(logits)
    d = gram[:, :2, 2:] - w @ gram[:, 2:, 2:]
    # gradient of mean over two queries of the kernel gain, logits have factor 4
    grad = 4 * w * (d - (w * d).sum(-1, keepdims=True))
    eps = 1e-6
    v = rng.normal(size=logits.shape)

    def score(z):
        return utility(weights(z), gram)[:, 1]

    numerical = (score(logits + eps * v) - score(logits - eps * v)) / (2 * eps)
    return dict(
        synthetic_f32_max=float(abs(rec - x).max()),
        directional_error=float(abs(numerical - (grad * v).sum((1, 2))).max()),
        gradient_norm=float(np.linalg.norm(grad)),
        zero_target_gradient=float(abs(utility(w, gram * 0)).max()),
    )


if __name__ == "__main__":
    print(json.dumps(dict(controls=observations(), algebra=algebra()), indent=2))
