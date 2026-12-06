"""Two equally sized detail experts sharing a public state and one gate per block."""

import torch
from torch import nn


class BlockExperts(nn.Module):
    def __init__(self, width, mode, scale):
        super().__init__()
        if mode not in ("fixed", "gated") or scale <= 0:
            raise ValueError("Invalid expert mode or training price scale")
        self.mode = mode
        self.scale = float(scale)
        inputs = width + 10

        def head(outputs, hidden):
            return nn.Sequential(
                nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs)
            )

        self.level = head(1, 64)
        self.experts = nn.ModuleList([head(16, 64), head(16, 64)])
        self.router = head(1, 32)
        # Different detail initializations give the initially neutral gate a gradient.
        # The level starts at the original decoder's block mean.
        for module in (self.level, self.router):
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)
        for expert in self.experts:
            nn.init.normal_(expert[-1].weight, std=0.01)
            nn.init.zeros_(expert[-1].bias)

    def features(self, state, addresses):
        return torch.cat((state, addresses.mean(dim=-2)), dim=-1)

    def gate(self, features):
        logits = self.router(features)
        return (logits if self.mode == "gated" else logits * 0).sigmoid()

    def forward(self, state, addresses, basis, valid, weight=None):
        features = self.features(state, addresses)
        g = self.gate(features) if weight is None else weight
        a, b = (expert(features) for expert in self.experts)
        detail = torch.lerp(a, b, g).double()
        detail = detail - detail.mean(dim=-1, keepdim=True)
        shape = (detail @ basis) @ basis.T
        detail = detail - torch.where(valid[..., None], shape, 0.0)
        return self.scale * (self.level(features).double() + detail)
