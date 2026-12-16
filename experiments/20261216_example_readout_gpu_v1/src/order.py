import numpy as np
from .identity import CFG


def truth(y):
    return np.stack((y, -y), axis=1)


def fit(a, y):
    x = a.reshape(len(a) * 2, -1).astype("f8")
    target = truth(y).ravel().astype("f8")
    mean = x.mean(0)
    scale = x.std(0)
    inv = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > 0)
    z = (x - mean) * inv
    penalty = len(x) * CFG["ridge"] * np.eye(x.shape[1])
    beta = np.linalg.solve(z.T @ z + penalty, z.T @ (target - target.mean()))
    # Store the calibration transform explicitly. No development statistics.
    return np.stack([mean, inv, beta, np.full_like(beta, target.mean())])


def predict(a, params):
    mean, inv, beta, bias = params
    x = a.astype("f8")
    scores = (((x - mean) * inv) @ beta) + bias[0]
    if not np.isfinite(scores).all():
        raise FloatingPointError("linear scores")
    return np.where(scores > 0, 1, -1).astype("i1")
