import torch
import torch.nn.functional as F


def cases(n, b, seed, matched=False):
    """N+8 tape. Window start 1..8. Equal and opposite traits coexist."""
    g = torch.Generator().manual_seed(seed)

    def uniform(*s):
        return torch.rand(*s, generator=g)

    def coin():
        return (uniform(b) > 0.5).float() * 2 - 1

    h = 1 + 0.35 * uniform(b)
    order = coin()
    visit = coin()
    trait = coin()
    phase = torch.randint(0, 8, (b,), generator=g)
    amp = 1 + 0.5 * uniform(b)
    level = torch.zeros(b, n + 8)
    # Independent last moves to make the adjacent-window loss nontrivial.
    level[:, n - 6 :] = 0.25 * torch.randn(b, 14, generator=g)
    if matched:
        # every base gives all eight combinations, nuisance variables identical
        order, visit, trait = [
            torch.tensor(sign, dtype=torch.float32).repeat(b)
            for sign in ([1, -1] * 4, [1, 1, -1, -1] * 2, [1] * 4 + [-1] * 4)
        ]
        h, phase, amp, level = [
            v.repeat_interleave(8, dim=0) for v in [h, phase, amp, level]
        ]
    q = 3 * n // 4
    peak = 5 * n // 8
    w = torch.zeros_like(level)
    for sign, l, r in [(1, n // 8, n // 4), (-1, 5 * n // 16, 7 * n // 16)]:
        level[:, l:r] = (sign * order * h)[:, None]
        w[:, l:r] = (sign * order * trait * amp)[:, None]
    level[:, q - 5 : q + 6] = (visit * h)[:, None]
    level[:, peak] = 0.8
    w[:, q] = visit * trait * amp
    bars = torch.stack(
        [level, level + 0.2 + w.relu(), level - 0.2 - (-w).relu(), level], -1
    )
    return bars, phase, q, peak


def hidden(x, i):
    mask = torch.zeros(x.shape[:2], dtype=torch.bool)
    mask[:, i] = True
    return mask


def wick(x):
    return torch.stack([x[..., 1] - x[..., 3], x[..., 3] - x[..., 2]], -1)


def order_indices(n, start):
    return (n // 8 + n // 4) // 2 - start, (5 * n // 16 + 7 * n // 16) // 2 - start


def objectives(model, case, stable):
    tape, phase, q, _ = case
    n = tape.shape[1] - 8
    x = tape[:, 1 : n + 1]
    prev = tape[:, :n]
    m = hidden(x, q - 1)
    safe = torch.zeros_like(m)
    offsets = torch.cat([(phase + 1) % 8, phase, (phase + 1) % 8])
    h, z, _ = model(
        torch.cat([x, prev, x]),
        torch.cat([safe, safe, m]),
        offsets if stable else 0 * offsets,
    )
    now, old, blind = z.chunk(3)
    full, _, miss = h.chunk(3)
    target = wick(x[:, q - 1])
    direct = F.mse_loss(model.price(full), x)
    shape = F.mse_loss(model.path(now), F.adaptive_avg_pool1d(x[:, :, 3], 16))
    delta = F.mse_loss(model.delta(now - old), x[:, -1] - prev[:, -1])
    similarity = F.cross_entropy(
        F.normalize(now) @ F.normalize(blind).T / 0.1, torch.arange(len(now))
    )
    # The bar BEFORE the blank supplies a visible price coordinate.
    bar = F.mse_loss(model.read(miss[:, q - 2]), target)
    root = F.mse_loss(model.ask(blind), target)
    return torch.stack([direct, shape, delta, similarity, bar, root])
