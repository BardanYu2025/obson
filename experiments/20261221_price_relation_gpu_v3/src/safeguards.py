"""Counterexamples with no market observations. Exercise the exact serialized projection."""

import copy
import torch
from .inference import check
from .train import change_target, opposite, same_new_bar


@torch.no_grad()
def regress(net):
    device = net.powers.device
    loc = torch.arange(1, 511, device=device)
    row = torch.arange(len(loc), device=device)
    for sign in [-1, 1]:
        x = torch.zeros((510, 512, 4), device=device)
        x[:, :, 2:] = 600
        x[row, loc, 1] = sign * 550
        z = net(x, True)
        r = net.read(z)
        assert torch.equal(net.recover(z, True), x)
        assert torch.equal(r[:, :30], net.context(x, True)[0])
        assert torch.unique(r[:, -1]).numel() == 510
        assert not torch.equal(r[124], r[188])  # one-based positions 126 and 190
        check(net, x[[124, 188]])
        k, v, _ = net.features(x, True)
        for a in k, v:
            assert (a[row, loc, 5].sign() == sign).all()
    # Different histories; a common last bar. Block every historical value.
    x = x[:2].clone()
    x[:, -2, 0] = x.new_tensor([300, -300])
    x[:, -1, 0] = 150
    empty = x.clone()
    empty[:, -1] = 0
    dead = copy.deepcopy(net)
    dead.value.weight.zero_()
    dead.value.bias.zero_()
    assert torch.equal(dead.read(dead(x, True)), dead.read(dead(empty, True)))
    assert change_target(x).square().sum() > 0
    # Arbitrary additive score h(history) + f(current) has exactly zero contrast.
    x[1, -1, 0] = -150
    h = torch.arange(64, device=device).reshape(2, 32).float()
    f = x[:, -1, :1].expand_as(h)
    d = same_new_bar(h + f, h, h + opposite(f))
    assert torch.count_nonzero(d) == 0 and torch.count_nonzero(net.change(d)) == 0
    assert change_target(x).square().sum() > 0
    assert torch.equal(
        net.aligned_difference(net(x, True), net(empty, True)),
        net.read(net(x, True)) - net.read(net(empty, True)),
    )
    return dict(
        gap_locations_each_sign=510,
        old_collision=False,
        dead_history_bypass=False,
        additive_skill=0.0,
    )
