"""Only total() knows which gradient is enabled."""

import math
import torch
from torch.nn import functional as F
from .identity import CFG
from .encoding import masks

TASKS = ("content", "delta", "mask", "similarity", "relations", "example")


def prototype(z):
    # 3 tasks x [support,query] x [negative,positive] x 8 x features.
    u = z.reshape(3, 2, 2, 8, 256)
    centers = F.normalize(u[:, 0].mean(2), dim=-1)
    query = u[:, 1].reshape(3, 16, 256)
    logits = query @ centers.transpose(1, 2) / CFG["example_temperature"]
    y = torch.arange(2, device=z.device).repeat_interleave(8).repeat(3)
    return F.cross_entropy(logits.reshape(-1, 2), y)


def contrast(z, allowed):
    u, v = z.chunk(2)
    scores = (u @ v.T / CFG["similarity_temperature"]).masked_fill(~allowed, -1e4)
    labels = torch.arange(len(u), device=z.device)
    return (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2


def relations(model, ctx, y):
    losses = []
    for size in (4, 8, 16):
        a, b = ctx.reshape(-1, 2 * size, 64).chunk(2, 1)
        old, new = y.reshape(-1, 2 * size, 3).chunk(2, 1)
        high = old[..., 1].amax(1, keepdim=True)
        low = old[..., 2].amin(1, keepdim=True)
        truth = torch.stack(
            [
                new[..., 1] > high,
                new[..., 0] > high,
                new[..., 2] < low,
                new[..., 0] < low,
            ],
            2,
        )
        v = torch.cat([a.mean(1, keepdim=True).expand_as(b), b], -1)
        losses.append(
            F.binary_cross_entropy_with_logits(model.relation(v), truth.float())
        )
    return torch.stack(losses).mean()


def forward(model, batch, step):
    code, y = batch["code"], batch["truth"]
    z, h, activity = model.read(code)
    ctx = model.conditioned(h, z)
    p = model.reconstruct(code, ctx)[:, :, :3]
    content = F.smooth_l1_loss(torch.asinh(p), torch.asinh(y))
    for n in (4, 16):

        def diff(x):
            return torch.asinh((x[:, n:] - x[:, :-n]) / math.sqrt(n))

        content = content + F.smooth_l1_loss(diff(p), diff(y))
    prev, now = z.chunk(2)
    delta = F.smooth_l1_loss(model.delta(now - prev), batch["delta"])
    relation = relations(model, ctx, y)
    hidden = []
    mask_terms = []
    for a, t, start in zip(
        batch["masked"].chunk(2), batch["fill"].chunk(2), masks(step), strict=True
    ):
        size = CFG["mask"]
        masked, rows, _ = model.read(a, hole=(start, size))
        out = model.impute(model.conditioned(rows[:, start : start + size], masked))
        mask_terms.append(F.smooth_l1_loss(out, t))
        hidden.append(masked)
    mask = (mask_terms[0] + mask_terms[1]) / 2
    sim = contrast(torch.cat(hidden), batch["valid"])
    n = CFG["lengths"][step % len(CFG["lengths"])]
    target = now if n == 512 else model.read(code[96:, -n:])[0]
    example = prototype(target)
    terms = (content / 3, delta, mask, sim, relation, example)
    taps = ((z,), (z,), tuple(hidden), tuple(hidden), (z,), (target,))
    return terms, taps, activity.detach().mean((0, 1))


def total(terms, alpha, enabled):
    weights = CFG["weights"]
    base = sum(w * loss for w, loss in zip(weights, terms[:-1], strict=True)) / sum(
        weights
    )
    extra = terms[-1]
    return base + alpha * (extra if enabled else extra.detach())


def inspect(model, terms, taps):
    # Only common encoding parameters. Exclude all auxiliary heads.
    pars = [
        p
        for name, p in model.named_parameters()
        if name.split(".")[0]
        not in {"condition", "price", "delta", "impute", "relation"}
    ]

    def flat(chunk):
        return torch.cat([v.detach().flatten() for v in chunk])

    rows = []
    zn = []
    for term, ends in zip(terms, taps, strict=True):
        grads = torch.autograd.grad(term, (*pars, *ends), retain_graph=True)
        rows.append(flat(grads[: len(pars)]))
        zn.append(flat(grads[len(pars) :]).norm())
    mat = torch.stack(rows)
    norm = mat.norm(dim=1)
    zn = torch.stack(zn)
    if not (
        torch.isfinite(mat).all()
        and torch.isfinite(zn).all()
        and (norm > 0).all()
        and (zn > 0).all()
    ):
        raise ArithmeticError(f"Missing gradient to encoder or embedding {norm} {zn}")
    base = mat.new_tensor(CFG["weights"]) @ mat[:-1] / sum(CFG["weights"])
    before = flat([p.clone().detach() for p in pars])
    return (
        pars,
        before,
        mat,
        base,
        dict(
            norms=norm.tolist(),
            z_norms=zn.tolist(),
            base_norm=base.norm().item(),
            gram=(mat @ mat.T).tolist(),
        ),
    )
