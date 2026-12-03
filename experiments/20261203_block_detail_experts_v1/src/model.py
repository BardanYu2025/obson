"""Causal interval encoder, FP32 public state and addressed historical readout."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .views import U


def geometry(g, valid):
    # g: [B,T,5] trade start/end, wall start/end, coverage. Terminal is last.
    a, b, _, wall, cov = g.unbind(-1)
    terminal = torch.zeros_like(valid)
    terminal[:, -1] = True
    qi, kj = terminal[:, :, None], terminal[:, None, :]
    market = ~(qi | kj)

    def pair(x):
        return x[:, :, None], x[:, None, :]

    ai, aj = pair(a)
    bi, bj = pair(b)
    di, dj = pair(b - a)
    vi, vj = pair(cov)
    endi, endj = pair(wall)
    both = torch.ones_like(bi - bj)

    def signed(x):
        return x.sign() * x.abs().log1p()

    inter = (torch.minimum(bi, bj) - torch.maximum(ai, aj)).clamp_min(0)
    union = di + dj - inter
    phi = torch.stack(
        (
            signed(bi - bj),
            signed(endi - endj),
            di.log1p() * both,
            dj.log1p() * both,
            (di.log1p() - dj.log1p()) * market,
            inter / union.clamp_min(1) * market,
            ((ai <= aj) & (bj <= bi) & market).float(),
            ((aj <= ai) & (bi <= bj) & market).float(),
            vi * both,
            vj * both,
            qi * both,
            kj * both,
        ),
        dim=-1,
    )
    legal = valid[:, :, None] & valid[:, None, :] & (endi >= endj) & (~kj | qi)
    return phi, legal


class IntervalBlock(nn.Module):
    def __init__(self, width, heads, ffn, deep):
        super().__init__()
        self.heads = heads
        self.before = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, ffn), nn.GELU(), nn.Linear(ffn, width))
        self.relation = nn.Sequential(
            nn.Linear(12, 32), nn.GELU(), nn.Linear(32, heads)
        )
        nn.init.zeros_(self.relation[-1].weight)
        nn.init.zeros_(self.relation[-1].bias)
        self.alpha = nn.Parameter(torch.zeros(heads)) if deep else None

    def forward(self, x, phi, allowed, first):
        batch, t, width = x.shape
        q, k, v = (
            self.qkv(self.before(x))
            .reshape(batch, t, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        if first is None:
            first = v
        else:
            alpha = self.alpha.sigmoid()[None, :, None, None]
            v = torch.cat(
                (torch.lerp(v[:, :, :-1], first[:, :, :-1], alpha), v[:, :, -1:]), dim=2
            )
        bias = 2 * self.relation(phi).tanh().permute(0, 3, 1, 2)
        bias = torch.cat((bias[..., :-1], torch.zeros_like(bias[..., -1:])), dim=-1)
        scores = q @ k.transpose(-1, -2) / math.sqrt(k.shape[-1]) + bias
        safe = allowed | (
            ~allowed.any(-1, keepdim=True)
            & torch.eye(t, device=x.device, dtype=torch.bool)
        )
        weights = (
            scores.masked_fill(~safe[:, None], -torch.inf).softmax(-1)
            * allowed[:, None]
        )
        y = x + self.out((weights @ v).transpose(1, 2).reshape(batch, t, width))
        return y + self.ff(self.ff_norm(y)), first


class Encoder(nn.Module):
    def __init__(self, width=768, heads=12, ffn=3072, layers=6):
        super().__init__()
        self.stem = nn.Linear(28, width)
        self.context = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, width))
        self.period = nn.Embedding(4, width)
        self.terminal = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.terminal, std=0.02)
        self.layers = nn.ModuleList(
            IntervalBlock(width, heads, ffn, i > 0) for i in range(layers)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, x, ctx, p, g, valid):
        emb = self.stem(x) + self.context(ctx) + self.period(p)
        seq = torch.cat((emb, self.terminal.expand(len(x), 1, -1)), 1)
        phi, allowed = geometry(
            F.pad(g, (0, 0, 0, 1)), F.pad(valid, (0, 1), value=True)
        )
        first = None
        for layer in self.layers:
            seq, first = layer(seq, phi, allowed, first)
        return self.norm(seq[:, -1])


class FilmBlock(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.cond = nn.Linear(dim, 2 * width)
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self, u, z):
        gain, shift = self.cond(z)[:, None].chunk(2, -1)
        return u + self.ff((1 + gain) * self.norm(u) + shift)


class Decoder(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.query = nn.Linear(10, width)
        self.blocks = nn.ModuleList(FilmBlock(dim, width) for _ in range(4))
        self.out = nn.Linear(width, 7)

    def forward(self, z, query):
        u = self.query(query)
        for block in self.blocks:
            u = block(u, z)
        return self.out(u)


def physical_output(raw, period, current, mu, sd):
    # De-standardize in FP64. Absolute value is nonnegative and admits zero.
    cols = [0, 2, 3, 4, 5, 6, 7]
    y = raw.double() * sd[period][:, cols] + mu[period][:, cols]
    close = torch.where(current, 0.0, y[:, 0].clamp(-20, 20))
    result = torch.cat(
        (
            close[:, None],
            y[:, 1:2].clamp(-20, 20),
            y[:, 2:4].abs().clamp_max(20),
            y[:, 4:].abs().clamp_max(32),
        ),
        dim=1,
    )
    finite = torch.isfinite(y)
    finite[:, 0] |= current  # The supplied current close is exact by definition.
    return result.masked_fill(~finite, float("nan"))


def apply_hour_fact(readout, fact):
    """Replace only body, upper/lower wick and log-volume of this one address."""
    values = fact[..., :4].to(readout)
    return torch.cat(
        (
            readout[..., :1],
            values[..., :1],
            values[..., 1:].clamp_min(0),
            readout[..., 5:],
        ),
        dim=-1,
    )


def calibrate(y, facts, units, basis):
    # y [G,16,7]. Every group uses canonical chronological order.
    p = y[:, :, 0]
    c = p + (facts[:, :2] - p @ basis) @ basis.T
    direct = y[:, :, 4].expm1()
    total = facts[:, 2].expm1().clamp_min(0.0)
    ordered = direct.sort(dim=1, descending=True).values
    # The simplex projection is translation invariant. Center before subtracting
    # a small observed total from a potentially very large provisional volume.
    origin = ordered[:, :1].detach()
    ordered = ordered - origin
    direct = direct - origin
    div = torch.arange(1, 17, device=y.device)
    # A fixed 16-wide prefix matrix also works in strict CUDA deterministic mode.
    prefix = ordered @ ordered.new_ones((16, 16)).triu()
    tau = (prefix - total[:, None]) / div
    n = (ordered > tau).sum(1).clamp_min(1)
    v = (direct - tau.gather(1, (n - 1)[:, None])).clamp_min(0.0)
    v = torch.where(total[:, None] > 0, v, 0.0)
    delta = facts[:, 3].sinh() * units
    x = torch.maximum(
        (-delta).clamp_min(0.0), (y[:, 0, 5].expm1() + y[:, -1, 6].expm1() - delta) / 2
    )
    oi0 = torch.cat((x.log1p()[:, None], y[:, 1:, 5]), dim=1)
    oi1 = torch.cat((y[:, :-1, 6], (x + delta).clamp_min(0.0).log1p()[:, None]), dim=1)
    return torch.cat(
        (
            c[:, :, None],
            y[:, :, 1:4],
            v.log1p()[:, :, None],
            oi0[:, :, None],
            oi1[:, :, None],
        ),
        dim=2,
    )


@dataclass
class _ReadPlan:
    expanded: np.ndarray
    requested: np.ndarray
    groups: np.ndarray
    group_positions: np.ndarray
    hour_groups: np.ndarray
    hour_positions: np.ndarray
    detail_groups: np.ndarray
    detail_positions: np.ndarray


def _read_plan(block, slot, requested, valid_groups, with_detail=False):
    requested = np.asarray(requested, dtype=int)
    if requested.ndim != 1 or np.any((requested < 0) | (requested >= len(block))):
        raise ValueError("Historical query index outside its address table")
    table, back = np.unique(requested, return_inverse=True)
    groups = np.unique(block[table])
    groups = groups[groups >= 0]
    near, near_rows = [], []
    if with_detail:
        for group in groups[groups < 4]:
            loc = np.flatnonzero(block == group)
            ordered = loc[np.argsort(slot[loc])]
            if np.array_equal(slot[ordered], np.arange(16)):
                near.append(group)
                near_rows.append(ordered)
    near_rows = np.asarray(near_rows, dtype=int).reshape(-1, 16)
    groups = groups[:0] if valid_groups is None else groups[valid_groups[groups]]
    hours, groups = groups[groups >= 28], groups[groups < 28]
    rows = []
    for group in groups:
        loc = np.flatnonzero(block == group)
        loc = loc[np.argsort(slot[loc])]
        if not np.array_equal(slot[loc], np.arange(16)):
            raise ValueError("Public block calendar does not supply 16 addresses")
        rows.append(loc)
    rows = np.asarray(rows, dtype=int).reshape(-1, 16)
    expanded = np.unique(np.r_[table, rows.ravel(), near_rows.ravel()])
    hourly = np.flatnonzero(np.isin(block, hours))
    if len(hourly) != len(hours):
        raise ValueError("Hourly landmark is not unique")
    return _ReadPlan(
        expanded,
        np.searchsorted(expanded, table)[back],
        groups,
        np.searchsorted(expanded, rows),
        block[hourly],
        np.searchsorted(expanded, hourly),
        np.asarray(near, dtype=int),
        np.searchsorted(expanded, near_rows),
    )


class StateModel(nn.Module):
    def __init__(
        self, arm, stats, width=768, heads=12, ffn=3072, layers=6, film_width=256
    ):
        super().__init__()
        if arm not in ("P2", "P3") or width <= 160 or width % heads:
            raise ValueError("Invalid arm or encoder width")
        self.arm = arm
        self.encoder = Encoder(width, heads, ffn, layers)
        self.history = Decoder(width, film_width)
        self.describe = nn.Sequential(
            nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 18)
        )
        if arm == "P3":
            # P3 packs [facts, shared h], P2 packs [shared h, remaining h].
            with torch.no_grad():
                for layer in [self.describe[0], *(b.cond for b in self.history.blocks)]:
                    layer.weight.copy_(layer.weight.roll(160, dims=1))
        for key, value in stats.items():
            self.register_buffer(key, torch.as_tensor(value, dtype=torch.float64))
        self.register_buffer("basis", torch.as_tensor(U, dtype=torch.float64))
        self.register_buffer(
            "block_period", torch.tensor([0] * 16 + [1] * 8 + [2] * 4 + [3] * 4)
        )

    def pack(self, h, facts):
        if self.arm == "P2":
            return h.float()
        return torch.cat((facts.detach().reshape(len(h), 160), h[:, :-160]), 1).float()

    def condition(self, z):
        if self.arm == "P2":
            return z
        facts = z[:, :160].reshape(-1, 32, 5)
        norm = (facts[:, :, :4] - self.f_mu[self.block_period]) / self.f_sd[
            self.block_period
        ]
        data = torch.where(facts[:, :, 4:] > 0, norm, 0.0).to(z.dtype)
        return torch.cat(
            (torch.cat((data, facts[:, :, 4:]), dim=2).flatten(1), z[:, 160:]), 1
        )

    def encode(self, sample):
        """A single sample or a batch with independently padded market histories."""
        if not isinstance(sample, (list, tuple)):
            device = self.encoder.terminal.device
            vals = [
                torch.as_tensor(a, device=device)[None]
                for a in (
                    sample.x,
                    sample.context,
                    sample.period,
                    sample.geom,
                    sample.valid,
                    sample.facts,
                )
            ]
            return self.pack(self.encoder(*vals[:5]), vals[5])
        if not sample:
            raise ValueError("Empty endpoint batch")
        device = self.encoder.terminal.device

        def padded(field):
            return nn.utils.rnn.pad_sequence(
                [torch.as_tensor(getattr(s, field)) for s in sample],
                batch_first=True,
            ).to(device)

        h = self.encoder(
            *(padded(k) for k in ("x", "context", "period", "geom", "valid"))
        )
        return self.pack(
            h, torch.as_tensor(np.stack([s.facts for s in sample]), device=device)
        )

    def read(self, z, query, period, current, block, slot, requested):
        """Only z and public calendar addresses. Batched tables return [B,K,7]."""
        if isinstance(query, np.ndarray) and query.ndim == 2:
            if len(z) != 1:
                raise ValueError(
                    "Supply one address table and requested-index array per endpoint"
                )
            return self.read_ragged(
                z, [(query, period, current, block, slot, requested)]
            )[0]
        parts = (query, period, current, block, slot, requested)
        if not len(z) or any(len(arg) != len(z) for arg in parts):
            raise ValueError("Address tables and states require the same batch size")
        post, direct, counts = zip(*self.read_ragged(z, list(zip(*parts))))
        return torch.stack(post), torch.stack(direct), sum(counts)

    def read_ragged(self, z, tables, *, gate_by_block=None):
        """Batch the FiLM layers and keep each endpoint's own query multiplicity and constraints."""
        if len(z) != len(tables) or not tables:
            raise ValueError("Expected one historical address table per state")
        valid = (
            (z[:, 4:160:5].detach().cpu().numpy() > 0)
            if self.arm == "P3"
            else [None] * len(tables)
        )
        plans = [
            _read_plan(block, slot, requested, flag, hasattr(self.history, "detail"))
            for (_, _, _, block, slot, requested), flag in zip(tables, valid)
        ]
        queries = nn.utils.rnn.pad_sequence(
            [
                torch.as_tensor(table[0][plan.expanded])
                for table, plan in zip(tables, plans)
            ],
            batch_first=True,
        ).to(z.device)
        state = self.condition(z)
        raw = self.history(state, queries)
        results = []
        for i, (table, plan) in enumerate(zip(tables, plans)):
            _, periods, current, _, _, _ = table
            expanded = plan.expanded

            def tensor(values):
                return torch.as_tensor(values, device=z.device)

            direct = physical_output(
                raw[i, : len(expanded)],
                tensor(periods[expanded]),
                tensor(current[expanded]),
                self.y_mu,
                self.y_sd,
            )
            if len(plan.detail_groups):
                pos = tensor(plan.detail_positions)
                ids = tensor(plan.detail_groups)
                valid_shape = z[i, :160].reshape(32, 5)[ids, 4] > 0
                shift = self.history.detail(
                    state[i].expand(len(ids), -1),
                    queries[i, pos],
                    self.basis,
                    valid_shape,
                    None if gate_by_block is None else gate_by_block[ids, None],
                )
                original = direct[pos]
                changed = torch.cat(
                    ((original[:, :, 0] + shift)[:, :, None], original[:, :, 1:]), dim=2
                )
                direct = torch.index_copy(
                    direct, 0, pos.flatten(), changed.flatten(0, 1)
                )
            post = direct
            if len(plan.groups):
                pos = tensor(plan.group_positions)
                group_ids = tensor(plan.groups)
                facts = z[i, :160].reshape(32, 5)[group_ids].double()
                fixed = calibrate(
                    direct[pos],
                    facts,
                    self.block_delta[self.block_period[group_ids]],
                    self.basis,
                )
                post = torch.index_copy(direct, 0, pos.flatten(), fixed.flatten(0, 1))
            if len(plan.hour_groups):
                pos = tensor(plan.hour_positions)
                facts = z[i, :160].reshape(32, 5)[tensor(plan.hour_groups)]
                post = torch.index_copy(
                    post, 0, pos, apply_hour_fact(direct[pos], facts)
                )
            ix = tensor(plan.requested)
            results.append((post[ix], direct[ix], len(expanded)))
        return results
