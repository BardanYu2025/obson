"""One shared-state update, with multi-positive scalar retrieval and a conserved turn budget."""

import math
import torch
from torch.nn import functional as F

from .common import DESIGN
from .data import AGES
from .model import scalar_key

FLOOR = -10000.0


def age_weights(valid):
    t = valid.shape[1]
    ages = torch.arange(t - 1, -1, -1, device=valid.device)
    bands = torch.stack([(ages >= lo) & (ages <= hi) for lo, hi in AGES])
    rows = valid[:, None, :] & bands
    n = rows.sum(-1, keepdim=True)
    return (rows / n.clamp_min(1)).sum(1) / (n.squeeze(-1) > 0).sum(
        1, keepdim=True
    ).clamp_min(1)


def logmass(logp, mask):
    return torch.logsumexp(logp.masked_fill(~mask, FLOOR), dim=-1)


def turn_budget(exact, weights, sign, logsign, alpha):
    # Chronological return rows. At boundaries a leg funds only its existing centre.
    left, right = sign[:, :-1], sign[:, 1:]
    none_pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 0), (1, 2), (2, 1))
    peak = logsign[:, :-1, 2] + logsign[:, 1:, 0]
    valley = logsign[:, :-1, 0] + logsign[:, 1:, 2]
    other = torch.logsumexp(
        torch.stack(
            [logsign[:, :-1, i] + logsign[:, 1:, j] for i, j in none_pairs], -1
        ),
        -1,
    )
    t = -torch.where(
        (left > 0) & (right < 0),
        peak,
        torch.where((left < 0) & (right > 0), valley, other),
    )
    # Both positive and negative candidates must exist for peak/valley to be distinguishable.
    varied = (logsign[:, :, 0] > FLOOR / 2) & (logsign[:, :, 2] > FLOOR / 2)
    c = (
        0.5
        * torch.minimum(weights[:, :-1], weights[:, 1:])
        * (varied[:, :-1] & varied[:, 1:])
    )
    base = (exact * weights).sum(-1)
    # Equivalent to leftover legs plus 2c[alpha*t+(1-alpha)*(exact_pair-t)].
    return base + ((2 * alpha - 1) * c * (2 * t - exact[:, :-1] - exact[:, 1:])).sum(-1)


def field_losses(model, z, b, diagnostics=None):
    q = model.queries(z, b["x"].shape[1])
    losses = []
    for f in range(6):
        first = int(f == 3)
        value = b["keys"][:, first:, f]
        valid = b["valid"][:, first:, f]
        ids = b["ids"][:, first:, f]
        keys = scalar_key(value, model.width)
        scores = (
            torch.bmm(q[:, first:, f], keys.transpose(1, 2)).float()
            / DESIGN["temperature"]
        )
        lp = F.log_softmax(scores.masked_fill(~valid[:, None, :], FLOOR), dim=-1)
        pos = (ids[:, :, None] == ids[:, None, :]) & valid[:, None, :]
        if diagnostics is not None:
            rank = scores.masked_fill(~valid[:, None, :], FLOOR)
            ties = (rank == rank.amax(-1, keepdim=True)) & valid[:, None, :]
            hit = (ties & pos).sum(-1) / ties.sum(-1).clamp_min(1)
            chance = pos.sum(-1) / valid.sum(-1, keepdim=True).clamp_min(1)
            unique = pos.sum(-1) == 1
            ages = torch.arange(value.size(1) - 1, -1, -1, device=value.device)
            groups = []
            for lo, hi in AGES:
                rows = valid & (ages >= lo) & (ages <= hi)
                groups.append(
                    torch.stack(
                        (
                            rows.sum(),
                            (hit * rows).sum(),
                            (chance * rows).sum(),
                            (unique & rows).sum(),
                            (hit * unique * rows).sum(),
                        )
                    )
                )
            diagnostics.append(torch.stack(groups))
        exact = -logmass(lp, pos)
        w = age_weights(valid)
        if f == 3:
            logs = torch.stack(
                [
                    logmass(lp, valid[:, None, :] & (value[:, None, :].sign() == s))
                    for s in (-1, 0, 1)
                ],
                -1,
            )
            loss = turn_budget(exact, w, value.sign(), logs, DESIGN["turn_alpha"])
        else:
            loss = (exact * w).sum(-1)
        losses.append(loss.mean())
    return losses


def wedge(a, b):
    return torch.stack(
        (
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
            a[..., 0] * b[..., 2] - a[..., 2] * b[..., 0],
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        ),
        dim=-1,
    )


def compose(x, y):
    s, a = x.split(3, -1)
    t, b = y.split(3, -1)
    return torch.cat((s + t, a + b + 0.5 * wedge(s, t)), -1)


def group_loss(scores, positive, valid):
    lp = F.log_softmax(scores.float().masked_fill(~valid, FLOOR), -1)
    eligible = valid[:, 0] & (valid & ~positive).any(-1)
    # Retain zero contributions for unsupported rows in a fixed pair batch.
    return (-logmass(lp, positive & valid) * eligible).mean()


def pair_losses(model, z, b):
    a, new = z.float().chunk(2, 0)
    old, keys = b["keys"].chunk(2, 0)
    valid = b["valid"].chunk(2, 0)[1]
    ids = b["ids"].chunk(2, 0)[1]
    t = new.shape[0]
    n = keys.size(1)
    picks = [n - 1, n - 2, n // 2, n // 4]
    raw_query = model.delta(new - a).reshape(t, 2, model.width).float()
    # A vanishing update must not acquire unit length or an unbounded normalization gradient.
    q = raw_query * torch.rsqrt(model.width + raw_query.square().sum(-1, keepdim=True))
    parts = []
    for i, (columns, mapper) in enumerate(
        [([0, 1, 2], model.shape_key), ([4, 5], model.activity_key)]
    ):
        values = keys[:, picks][:, :, columns]
        vec = F.normalize(
            mapper(scalar_key(values, model.width).flatten(-2)).float(), dim=-1
        )
        target = ids[:, picks][:, :, columns]
        pos = (target == target[:, :1]).all(-1)
        ok = valid[:, picks][:, :, columns].all(-1)
        parts.append(
            group_loss(
                (q[:, i, None, :] * vec).sum(-1) / DESIGN["temperature"], pos, ok
            )
        )

    def step(k):
        s = torch.stack((k[..., 0], k[..., 1] - k[..., 2], k[..., 4]), -1) / math.sqrt(
            n
        )
        return torch.cat((s, torch.zeros_like(s)), -1)

    g0, g1 = model.geometry(a).float(), model.geometry(new).float()
    out, entries = step(old[:, 0]), step(keys[:, picks])
    common = compose(-out, g0)
    natural = compose(common[:, None, :], entries)
    wrong_order = compose(entries[:, 0], common)
    options = torch.stack((natural[:, 0], wrong_order, natural[:, 1], natural[:, 2]), 1)
    residual = compose(-options, g1[:, None, :])
    scores = -(residual.square().sum(-1)) / DESIGN["temperature"]
    # With identical entering increments or a zero commutator, both columns are legitimate.
    common_sum = step(old[:, 1:])[..., :3].sum(1)
    same_order = wedge(common_sum, entries[:, 0, :3]).abs().amax(-1) < 1e-7
    equal = (entries == entries[:, :1]).all(-1)
    positives = torch.stack((equal[:, 0], same_order, equal[:, 1], equal[:, 2]), 1)
    ok = b["valid"][:, :, 4].all(1)
    ok = ok[:t] & ok[t:]
    return 0.5 * (parts[0] + parts[1]), group_loss(
        scores, positives, ok[:, None].expand_as(positives)
    )


def mixed_loss(model, b, audit=None):
    z = model.encoder(b["x"])
    scalars = field_losses(model, z, b) + list(pair_losses(model, z, b))
    terms = torch.stack(scalars)
    if audit is not None:
        # Paired tasks reside in one graph. Probe their weighted gradients at the public bottleneck.
        grads = torch.stack(
            [
                torch.autograd.grad(term * w, z, retain_graph=True)[0]
                .detach()
                .float()
                .flatten()
                for term, w in zip(scalars, DESIGN["weights"])
            ]
        )
        audit["weighted_state_gradient_norms"] = grads.norm(dim=1).cpu().tolist()
        normalized = F.normalize(grads, dim=1)
        audit["weighted_state_gradient_cosine"] = (
            (normalized @ normalized.T).float().cpu().tolist()
        )
        overlap = (b["ids"][:, 1:, 0] == b["ids"][:, 1:, 3]).float().mean()
        audit["equal_body_and_close_return_fraction"] = float(overlap)
    return torch.dot(terms, terms.new_tensor(DESIGN["weights"])), terms.detach()
