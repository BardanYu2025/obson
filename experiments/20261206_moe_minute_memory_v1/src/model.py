"""One 3072-byte market state. The public price decoder accepts no encoder sequence."""

import torch
from torch import nn
from torch.nn import functional as F

from .views import U


def mlp(inp, hidden, out):
    return nn.Sequential(nn.Linear(inp, hidden), nn.GELU(), nn.Linear(hidden, out))


def pool(sequence, valid, logits):
    weights = logits.float().masked_fill(~valid, -1e9).softmax(-1) * valid
    return (weights[..., None] * sequence).sum(-2)


class Experts(nn.Module):
    def __init__(self, width, cue):
        super().__init__()
        self.shared = mlp(width, 2 * width, width)
        self.router = nn.Linear(width, 4)
        self.cues = nn.ModuleList(nn.Linear(cue, width, bias=False) for _ in range(4))
        self.experts = nn.ModuleList(mlp(width, width, width) for _ in range(4))

    def forward(self, h, cues, valid):
        flat = h.flatten(0, 1)
        logits = self.router(flat).float()
        scores, which = logits.topk(2, dim=-1)
        gates = scores.softmax(-1)
        valid = valid.flatten()
        mixed = self.shared(flat)
        counts = []
        for e, expert in enumerate(self.experts):
            rows, choice = torch.where((which == e) & valid[:, None])
            value = expert(flat[rows] + self.cues[e](cues[e].flatten(0, 1)[rows]))
            part = (value * gates[rows, choice, None]).to(mixed.dtype)
            # Each selected expert has unique row indices; all selected tokens are served.
            mixed = torch.index_add(mixed, 0, rows, part)
            counts.append(rows.numel())
        stats = torch.cat(
            (logits.new_tensor(counts), (logits.softmax(-1) * valid[:, None]).sum(0))
        )
        return mixed.reshape_as(h), stats


class Layer(nn.Module):
    def __init__(self, width, heads, deep):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.ffnorm = nn.LayerNorm(width)
        self.ff = mlp(width, 4 * width, width)
        self.bias = nn.Linear(4, heads, bias=False)
        nn.init.zeros_(self.bias.weight)
        self.mix = nn.Parameter(torch.zeros(heads)) if deep else None

    def forward(self, x, cues, valid, relation, legal, first):
        b, length, width = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .reshape(b, length, 3, self.heads, -1)
            .permute(2, 0, 3, 1, 4)
        )
        if first is None:
            first = v
        else:
            v = torch.lerp(
                v, first, self.mix.sigmoid().to(v.dtype)[None, :, None, None]
            )
        bias = 2 * self.bias(relation).tanh().permute(0, 3, 1, 2)
        # Keep a finite self row for padding. Invalid rows never serve as keys or enter pooling.
        bias = bias.masked_fill(~legal[:, None], float("-inf"))
        h = F.scaled_dot_product_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=bias.contiguous()
        )
        x = x + self.out(h.transpose(1, 2).reshape(b, length, width))
        y = self.ffnorm(x)
        if isinstance(self.ff, Experts):
            y, stats = self.ff(y, cues, valid)
        else:
            y, stats = self.ff(y), x.new_zeros(8, dtype=torch.float32)
        return x + y, first, stats


class ReadLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qnorm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, dropout=0, batch_first=True)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.norm = nn.LayerNorm(width)
        self.ff = mlp(width, width * 2, width)

    def forward(self, query, memory, own):
        q = self.qnorm(query)
        mask = (own * self.scale).to(q.dtype)
        read, _ = self.attn(q, memory, memory, attn_mask=mask, need_weights=False)
        query = query + read
        return query + self.ff(self.norm(query))


class Embedding(nn.Module):
    def __init__(self, arm, stats, seed, width=768, heads=12, cue=128, read_width=256):
        super().__init__()
        if arm not in ("dense", "moe"):
            raise ValueError(arm)
        torch.manual_seed(seed)
        self.price = nn.Linear(16, cue)
        self.activity = nn.Linear(12, cue)
        self.coarse = nn.Linear(2 * cue, cue)
        self.stem = nn.Linear(4 * cue, width)
        self.clock = mlp(8, 64, width)
        self.period = nn.Embedding(4, width)
        self.layers = nn.ModuleList(Layer(width, heads, i > 0) for i in range(6))
        self.norm = nn.LayerNorm(width)
        self.global_score = nn.Linear(width, 2)
        self.semantic = nn.Linear(width, 128)
        self.dynamic = nn.Linear(width, 96)
        self.local_score = nn.Linear(width, 1)
        self.slot_phase = nn.Parameter(torch.zeros(4))
        self.local = nn.Linear(width, 24)
        self.gmemory = nn.Linear(384, read_width)
        self.lmemory = nn.Linear(24, read_width)
        self.slot_pos = nn.Parameter(torch.randn(16, read_width) * 0.02)
        self.address = nn.Linear(10, read_width)
        self.reader = nn.ModuleList(ReadLayer(read_width) for _ in range(2))
        self.level = mlp(read_width, 64, 1)
        self.path = mlp(read_width, 64, 1)
        self.shape = mlp(read_width, 64, 3)
        self.quantity = mlp(read_width, 64, 3)
        self.description = mlp(384, 128, 18)
        self.innovation = mlp(96, 128, 4)
        self.register_buffer("basis", torch.tensor(U, dtype=torch.float64))
        self.register_buffer("own", F.one_hot(1 + torch.arange(64) // 4, 17).float())
        periods = torch.tensor([0] * 16 + [1] * 8 + [2] * 4 + [3] * 4)
        for key in ("f_mu", "f_sd"):
            self.register_buffer(
                key, torch.as_tensor(stats[key], dtype=torch.float32)[periods]
            )
        # Install replacements only after initializing every shared parameter.
        if arm == "moe":
            torch.manual_seed(seed + 911)
            for i in (2, 5):
                self.layers[i].ff = Experts(width, cue)

    def add_minute_writer(self, hidden, seed):
        if hasattr(self, "minute_writer"):
            raise ValueError("Minute writer already installed")
        # Use a private CPU initialization; preserve the restored RNG of the parent.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 33071)
            writer = nn.Sequential(
                nn.Linear(self.local.in_features, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, 6),
            )
            nn.init.zeros_(writer[-1].weight)
            nn.init.zeros_(writer[-1].bias)
        self.minute_writer = writer.to(self.local.weight.device)

    def encode(self, batch):
        x, clock, geom, valid = (batch[k] for k in ("x", "context", "geom", "valid"))
        price_fields = [0, 1, 2, 3, 8]
        flow_fields = [4, 5, 6, 7]

        def cols(fields):
            return [k + offset for offset in (0, 9, 18) for k in fields]

        p = self.price(x[:, :, cols(price_fields) + [27]])
        a = self.activity(x[:, :, cols(flow_fields)])
        both = x[:, :, 9:13].bool().any(-1) & x[:, :, 13:17].bool().any(-1)
        lookup = batch["coarse"]
        ids = torch.arange(len(x), device=x.device)[:, None, None]
        coarse = self.coarse(torch.cat((p, a), -1))[ids, lookup.clamp_min(0)]
        count = (lookup >= 0).sum(-1, keepdim=True).clamp_min(1)
        s = (coarse * (lookup >= 0)[..., None]).sum(-2) / count
        cues = (p, a, p * a * both[..., None], s)
        h = (
            self.stem(torch.cat(cues, -1))
            + self.clock(clock)
            + self.period(batch["period"])
        )
        start, end, _, wall, _ = geom.unbind(-1)

        def difference(t):
            d = t[:, :, None] - t[:, None, :]
            return d.sign() * d.abs().log1p()

        overlap = (
            torch.minimum(end[:, :, None], end[:, None, :])
            - torch.maximum(start[:, :, None], start[:, None, :])
        ).clamp_min(0)
        union = (
            torch.maximum(end[:, :, None], end[:, None, :])
            - torch.minimum(start[:, :, None], start[:, None, :])
        ).clamp_min(1)
        duration = (end - start).clamp_min(0).log1p()
        relation = torch.stack(
            (
                difference(end),
                difference(wall),
                overlap / union,
                duration[:, :, None] - duration[:, None, :],
            ),
            -1,
        )
        legal = (
            (wall[:, :, None] >= wall[:, None, :])
            & valid[:, :, None]
            & valid[:, None, :]
        )
        legal = legal | torch.eye(h.shape[1], device=h.device, dtype=torch.bool)[None]
        first = None
        route = []
        for idx, layer in enumerate(self.layers):
            h, first, stat = layer(h, cues, valid, relation, legal, first)
            if idx in (2, 5):
                route.append(stat)
        h = self.norm(h)
        score = self.global_score(h)
        sem = self.semantic(pool(h, valid, score[:, :, 0]))
        dyn = self.dynamic(pool(h, valid, score[:, :, 1]))
        rows = batch["rows"].reshape(len(h), 16, 4)
        addr = torch.arange(len(h), device=h.device)[:, None, None]
        local = h[addr, rows]
        ok = valid[addr, rows]
        memory = self.local(
            pool(local, ok, self.local_score(local).squeeze(-1) + self.slot_phase)
        ) * ok.any(-1, keepdim=True)
        if hasattr(self, "minute_writer"):
            # Keep a separate ordered six-coordinate residual per historical minute.
            detail = self.minute_writer(local) * ok[..., None]
            memory = memory + detail.flatten(-2)
        z = torch.cat(
            (batch["facts"].flatten(1), sem, dyn, memory.flatten(1)), 1
        ).float()
        return z, torch.stack(route)

    def global_features(self, z):
        f = z[:, :160].reshape(-1, 32, 5)
        norm = (f[:, :, :4] - self.f_mu) / self.f_sd
        f = torch.cat((torch.where(f[:, :, 4:] > 0, norm, 0), f[:, :, 4:]), -1)
        return torch.cat((f.flatten(1), z[:, 160:384]), 1)

    def decode(self, z, query):
        g = self.global_features(z)
        mem = torch.cat(
            (
                self.gmemory(g)[:, None],
                self.lmemory(z[:, 384:].reshape(-1, 16, 24)) + self.slot_pos,
            ),
            1,
        )
        u = self.address(query)
        for layer in self.reader:
            u = layer(u, mem, self.own)
        by_block = u.reshape(len(z), 4, 16, -1)
        # Price positions remain small log-ratios, even when trunk matmuls use BF16.
        level = self.level(by_block.mean(2)).double() * 0.005
        d = self.path(by_block).squeeze(-1).double() * 0.002
        d = d - d.mean(-1, keepdim=True)
        facts = z[:, :20].reshape(-1, 4, 5).flip(1).double()
        correction = (facts[:, :, :2] - d @ self.basis) @ self.basis.T
        close = (level + d + torch.where(facts[:, :, 4:] > 0, correction, 0)).flatten(1)
        raw = self.shape(u).double()
        body = raw[:, :, 0] * 0.002
        upper, lower = (raw[:, :, 1:].square() * 0.001).unbind(-1)
        opening = close - body
        logs = torch.stack(
            (
                opening,
                torch.maximum(opening, close) + upper,
                torch.minimum(opening, close) - lower,
                close,
            ),
            -1,
        )
        return logs, self.quantity(u).float()

    def prices(self, z, query, anchor):
        logs, _ = self.decode(z, query)
        return anchor.double().reshape(-1, 1, 1) * logs.exp()
