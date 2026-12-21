"""Runtime invariants checked on training-only windows, before and after updates."""

import torch

from .attention import timeline
from .data import clear
from .history import local, scene, take, targets
from .learner import policy_loss, questions, routes


def graph(m):
    dev = m.device
    q = torch.randn(4, 2, 5, device=dev)
    g = torch.randn(4, 32, device=dev)
    bank = torch.randn(4, 2, 5, 32, device=dev)
    cost = m.reader(g, q, bank).square().mean(-1)
    key = torch.randn(4, 4, 10, device=dev)
    logits = m.policy["active"](g, q, key)
    val = policy_loss(logits, cost)
    assert torch.autograd.grad(val, cost, allow_unused=True)[0] is None
    assert torch.autograd.grad(cost.mean(), logits, allow_unused=True)[0] is None
    # A hand-crafted better evidence item must be pushed up, worse pushed down.
    u = torch.zeros_like(logits, requires_grad=True)
    loss = torch.tensor([1.0, 0.0, 2.0, 1.0, 1.0], device=dev).expand_as(logits)
    grad = torch.autograd.grad(policy_loss(u, loss), u)[0]
    assert (grad[:, :, 1] < 0).all() and (grad[:, :, 2] > 0).all()


@torch.no_grad()
def hidden_test(m, x):
    # Modify OHLC inside each hole and change the hidden closing level. The
    # first visible return/gap must change by the opposite amount in raw input.
    raw = timeline(x)
    t = torch.arange(512, device=x.device)
    checked = 0
    for w in (4, 8, 16, 32):
        for start in (w, 256, 512 - 2 * w):
            seen = ((t < start) | (t >= start + w)).expand(len(x), -1)
            altered = raw.clone()
            h = altered[:, start : start + w]
            h.add_(777)
            h[:, :, 1] += 33
            h[:, :, 2] -= 55
            h[:, -1, 3] += 7
            o, hi, lo, c = altered.unbind(-1)
            prev = torch.cat([o[:, :1], c[:, :-1]], 1)
            y = torch.stack([c - prev, o - prev, hi - c, c - lo], 2).float()
            assert not torch.equal(y[:, start + w], x[:, start + w])
            assert torch.equal(clear(y, seen), clear(x, seen))
            for side in (1, -1):
                a, b = [scene(m.models, z, seen, side) for z in (x, y)]
                assert not torch.equal(targets(x, seen, side), targets(y, seen, side))
                assert all(torch.equal(i, j) for i, j in zip(a, b))
                assert not a.allowed[:, max(0, start - 8) : start + w + 8].any()

                def read(s):
                    r = routes(m, s, side, 111)
                    j = torch.stack(list(r.values()), 2)
                    assert (take(s.allowed, j.clamp_min(0)) | (j < 0)).all()
                    evidence = local(s, j)
                    answer = m.reader(s.g, questions(s), evidence)
                    return j, evidence, answer

                assert all(torch.equal(u, v) for u, v in zip(read(a), read(b)))
                checked += 1
    return checked


@torch.no_grad()
def witness(m, x, visible):
    s = scene(m.models, x, visible, 1)
    j = routes(m, s, 1, 979)
    idx = torch.stack(list(j.values()), 2)
    assert (take(s.allowed, idx.clamp_min(0)) | (idx < 0)).all()
    evidence = local(s, idx)
    val = m.reader(s.g, questions(s), evidence)
    assert torch.isfinite(val).all()
    assert (evidence[:, :, 0] == 0).all()
    # A policy cannot affect the reader when local evidence is held constant.
    same = m.reader(s.g, questions(s), evidence[:, :, :1].expand_as(evidence))
    assert torch.equal(same, same[:, :, :1].expand_as(same))
    net = m.models[0]
    rec = net(x, True)
    assert torch.equal(net.recover(rec, True), x)
    neutral = x.clone()
    neutral[:, -1] = 0
    old = net(neutral, True)
    change = net.aligned_difference(rec, old)
    assert torch.equal(change, net.read(rec) - net.read(old))
    return {
        k: z.cpu()
        for k, z in dict(
            record=rec,
            context=s.g,
            address=idx,
            local=evidence,
            output=val,
            delta=change,
        ).items()
    }
