"""A fixed nonlinear basis plus a linear ridge readout for signed close moves."""

import math

import numpy as np
import torch

from .market import CONFIG


def packed_control(all_moves):
    # A known, dense 768-number code containing all 511 true moves of its own window.
    k = np.arange(768)[None, :]
    basis = np.cos((np.arange(511)[:, None] + 0.5) * k * np.pi / 768) * math.sqrt(
        2 / 768
    )
    basis[:, 0] /= math.sqrt(2)
    return all_moves @ basis


def edge_features(tokens, edge):
    current = tokens[:, edge + 1]
    return torch.cat((current, current - tokens[:, edge]), dim=1)


def basis_matrix(width, device):
    rng = np.random.default_rng(CONFIG["basis_seed"])
    values = rng.standard_normal((width, CONFIG["random_features"])) / math.sqrt(width)
    return torch.as_tensor(values, device=device, dtype=torch.float64)


def design(x, mean, scale, random):
    standardized = (x.double() - mean) / scale
    return torch.cat((standardized, torch.relu(standardized @ random)), dim=1)


def solve(x, y, random):
    x, y = x.double(), y.double()
    mean = x.mean(0)
    scale = x.std(0, correction=0)
    scale = torch.where(scale > 0, scale, 1.0)
    a = design(x, mean, scale, random)
    center, intercept = a.mean(0), y.mean(0)
    a -= center
    gram = a.T @ a
    gram.diagonal().add_(len(x) * CONFIG["ridge"])
    rhs = a.T @ (y - intercept)
    coeff = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
    residual = (gram @ coeff - rhs).norm() / rhs.norm().clamp_min(1e-12)
    if not torch.isfinite(residual).item() or residual.item() > 1e-7:
        raise ValueError("Ridge normal equations were not solved accurately")
    return {
        "mean": mean,
        "scale": scale,
        "center": center,
        "intercept": intercept,
        "coeff": coeff,
        "fit_mae": (a @ coeff + intercept - y).abs().mean(),
        "zero_mae": y.abs().mean(),
        "relative_stationarity": residual,
    }


def fit(x, y, local=False):
    if len(x) != len(y) or (local and x.shape[1] != y.shape[1] + 1):
        raise ValueError("Misaligned readout fitting windows or edges")
    random = basis_matrix(x.shape[-1] * (2 if local else 1), x.device)
    if local:
        # Every edge has its own coefficients, just as in the global multi-output solve.
        models = []
        for j in range(y.shape[1]):
            models.append(solve(edge_features(x, j), y[:, j : j + 1], random))
            if (j + 1) % 48 == 0:
                print(f"  local readout {j + 1}/{y.shape[1]} edges", flush=True)
        obj = {k: torch.stack([m[k] for m in models]) for k in models[0]}
    else:
        obj = solve(x, y, random)
    obj.update(random=random, local=local)
    if not all(
        t.isfinite().all().item() for t in obj.values() if isinstance(t, torch.Tensor)
    ):
        raise ValueError("Nonfinite fitted readout")
    return {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in obj.items()}


def predict(state, x):
    m = {
        k: v.to(x.device) if isinstance(v, torch.Tensor) else v
        for k, v in state.items()
    }

    def apply(features, model):
        a = design(features, model["mean"], model["scale"], m["random"])
        return (a - model["center"]) @ model["coeff"] + model["intercept"]

    if m["local"]:
        cols = []
        for j in range(x.shape[1] - 1):
            row = {
                key: m[key][j]
                for key in ("mean", "scale", "center", "coeff", "intercept")
            }
            cols.append(apply(edge_features(x, j), row))
        pred = torch.cat(cols, dim=1)
    else:
        pred = apply(x, m)
    if not pred.isfinite().all().item():
        raise ValueError("Nonfinite decoded moves")
    return pred.cpu().numpy()
