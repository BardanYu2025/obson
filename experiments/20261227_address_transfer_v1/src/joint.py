"""Prior Joint only. Inputs and parameters are entirely synthetic."""

import math
import torch
from torch import nn
import torch.nn.functional as F

N = 512

D, HEADS, DEPTH = N, 8, 6
FREQ = D // HEADS // 2
WIDTH = 8 * N
CONTENT = WIDTH - 3


def ortho(x):
    # Sign chosen so a matrix already on the Stiefel manifold is unchanged.
    q, r = torch.linalg.qr(x)
    return q * torch.where(r.diagonal() < 0, -1.0, 1.0)


def matrix(m, n):
    return nn.Parameter(nn.init.orthogonal_(torch.empty(m, n)))


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = matrix(N, N)
        self.fold = nn.ParameterList(
            [matrix(2 * D, D) for _ in range(int(math.log2(D // 8)))]
        )
        self.end = nn.Parameter(torch.randn(3, WIDTH) / math.sqrt(WIDTH))

    def matrices(self):
        return (
            ortho(self.time),
            [ortho(a) for a in self.fold],
            F.normalize(self.end, dim=1).unbind(),
        )

    @staticmethod
    def pack(h, matrices):
        q, folds, vectors = matrices
        h = q[:, -h.shape[1] :] @ h
        for b in folds:
            h = h.reshape(len(h), -1, 2 * D) @ b
        v = h.flatten(1)
        for w in vectors:
            v = v - 2 * (v @ w)[:, None] * w
        return v[:, :CONTENT].contiguous()

    @staticmethod
    def unpack(c, matrices):
        q, folds, vectors = matrices
        v = F.pad(c, (0, 3))
        for w in reversed(vectors):
            v = v - 2 * (v @ w)[:, None] * w
        h = v.reshape(len(v), -1, D)
        for b in reversed(folds):
            h = (h @ b.T).reshape(len(v), -1, D)
        return q.T @ h
