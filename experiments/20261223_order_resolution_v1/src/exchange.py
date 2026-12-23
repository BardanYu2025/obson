"""Balanced artificial order questions. No market or model input."""

import itertools
import torch
from .series import walks
from .identity import CFG


def slots(split):
    # Four initial bars and eight terminal bars are untouched, with neutral separators.
    v = torch.tensor(
        [
            p
            for p in itertools.combinations(range(4, 24), 3)
            if p[1] - p[0] >= 2 and p[2] - p[1] >= 2
        ]
    )
    assert len(v) == 816 and split in (0, 1)
    g = torch.Generator().manual_seed(CFG["position_seed"])
    b = CFG["families"]
    return v[torch.randperm(len(v), generator=g)[split * b : (split + 1) * b]]


def labels(x):
    upper = x[:, :, 1]
    lower = x[:, :, 2]
    clear = ((upper == upper.amax(1, keepdim=True)).sum(1) == 1) & (
        (lower == lower.amin(1, keepdim=True)).sum(1) == 1
    )
    return clear.float() * (lower.argmin(1) - upper.argmax(1)).sign()


def pack(split):
    b = CFG["families"]
    pos = slots(split)
    left, mid, right = pos.T
    raw = walks(CFG["case_keys"][split], b)
    top = raw[:, :, 1].amax(1)
    low = raw[:, :, 2].amin(1)
    a = ((top + low) / 2).round()

    def bar(h, lower):
        return torch.stack((a, h, lower, a), 1)

    small = bar(a + 1, a - 1)
    wide = bar(top + 1, low - 1)
    down = bar(a + 1, low - 3)
    up = bar(top + 3, a - 1)
    assert (top - low >= 4).all()
    index = torch.arange(b)

    def frame(f, g, h):
        x = raw.clone()
        x[index, left] = f
        x[index, mid] = g
        x[index, right] = h
        return x

    simple = torch.stack([frame(up, small, down), frame(down, small, up)], 1)
    joint = torch.stack(
        [
            frame(wide, down, small),
            frame(small, down, wide),
            frame(wide, up, small),
            frame(small, up, wide),
        ],
        1,
    )
    # Within each pair only exchange the same two event bars.
    for x in (simple, joint):
        assert torch.equal(x[index, 0::2, left], x[index, 1::2, right])
        assert torch.equal(x[index, 0::2, right], x[index, 1::2, left])
        assert not (x[:, 0::2] - x[:, 1::2]).abs().sum(-1).ne(0).sum(2).ne(2).any()
        assert (x[:, :, :4] == raw[:, None, :4]).all() and (
            x[:, :, -8:] == raw[:, None, -8:]
        ).all()
        assert (x[:, :, :, 0] == x[:, 0:1, :, 0]).all() and (
            x[:, :, :, 3] == x[:, 0:1, :, 3]
        ).all()
        assert (x[:, :, :, 1] >= torch.maximum(x[:, :, :, 0], x[:, :, :, 3])).all()
        assert (x[:, :, :, 2] <= torch.minimum(x[:, :, :, 0], x[:, :, :, 3])).all()
    assert torch.equal(joint[:, 0] - joint[:, 1], joint[:, 2] - joint[:, 3])
    out = {}
    for name, group, y in [
        ("swap", simple, [1, -1]),
        ("context", joint, [1, -1, -1, 1]),
    ]:
        x = group.flatten(0, 1)
        t = labels(x)
        assert (t.reshape(b, -1) == torch.tensor(y)).all()
        out[name] = x, t
    return out
