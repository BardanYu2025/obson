"""Analytical oracle for frozen diagnostic use only."""
import torch
from net import Hierarchy, rope


def inverse_block(block, x, mask):
    # Mathematical inverse of encoder only. Does not call the trainable decoder.
    batch, size, dim = x.shape
    if size == 512:
        x, mask = x.reshape(-1, 8, dim), mask.reshape(-1, 8)
    n = x.size(1)
    a, b = x.chunk(2, -1)
    a = a - .1 * block.mlp(b) * mask[..., None]
    h = block.qkv(block.norm(block.in_proj(a))).reshape(len(x), n, 3, -1, 16)
    q, k, v = h.permute(2, 0, 3, 1, 4).unbind()
    valid = mask[:, None, None, :] & torch.ones(n,n, dtype=torch.bool).tril()
    logits = rope(q) @ rope(k).transpose(-1,-2) / 4
    z = logits.masked_fill(~valid, -1e4).softmax(-1) @ v
    b = b - .1 * block.out_proj(z.transpose(1, 2).reshape(len(a), n, -1)) * mask[..., None]
    return torch.cat((a, b), -1).reshape(batch, size, dim)


def undo(rotation, x):
    d = len(rotation.raw)
    return x @ rotation(torch.eye(d, dtype=x.dtype)).T


def inverse(encoder, z, t, linear):
    x = z.reshape(-1, 1, 2048)
    for i in (2,1,0):
        b, n, d = x.shape
        x = undo(encoder.time[i], x.reshape(b, n, 8, -1).transpose(2,3))
        x = x.transpose(2,3).reshape(b, -1, d//8)
        if not linear:
            x = inverse_block(encoder.blocks[i], x, Hierarchy.active(t, 8*n))
    return undo(encoder.fields, x)
