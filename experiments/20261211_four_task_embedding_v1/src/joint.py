"""Four mandatory tasks; a full logical similarity batch with exact encoder replay.

No dropout or batch-dependent layers are allowed in the encoder. The first pass
caches values, task heads differentiate independent state leaves, and a second
encoder pass applies those state derivatives. This is the chain rule, not a
teacher/stop-gradient approximation. No optimizer update occurs between passes.
"""

import numpy as np
import torch
from torch.nn import functional as F

from .common import DESIGN, EVALUATION
from .prices import batch, local_features
from .loss import LABELS, per_window


def hidden_positions(addresses, step, length=512):
    rows = []
    for view in (0, 1):
        for run, offset in addresses:
            rng = np.random.default_rng([DESIGN["mask_seed"], step, run, offset, view])
            mask = np.zeros(length, dtype=bool)
            count = max(1, round(length * DESIGN["mask_fraction"]))
            # Nonadjacent spans: merging adjacent draws must not exceed max span.
            for start in rng.permutation(length):
                size = min(DESIGN["mask_span"], count - int(mask.sum()), length - start)
                stop = start + size
                if mask[max(0, start - 1) : min(length, stop + 1)].any():
                    continue
                mask[start:stop] = True
                if mask.sum() == count:
                    break
            if mask.sum() != count:
                raise ValueError("Unable to construct the declared mask budget")
            rows.append(mask)
    return np.stack(rows)


def mask_inputs(x, hidden):
    y = x.clone()
    y[..., :3] = y[..., :3].masked_fill(hidden[..., None], 0)
    gap_hidden = hidden.clone()
    gap_hidden[:, 1:] |= hidden[:, :-1]
    y[..., 3] = y[..., 3].masked_fill(gap_hidden, 0)
    y[..., 4] = y[..., 4].masked_fill(gap_hidden, 0)
    y[..., 6] = hidden.to(y.dtype)
    # Time/idle is public. All price fields dependent on a hidden bar are gone.
    return y


def training_batch(market, addresses, step, device):
    if len(addresses) < 2:
        raise ValueError("Similarity variance requires at least two mother windows")
    b = batch(market, addresses, True, device)
    b["hidden"] = torch.as_tensor(hidden_positions(addresses, step), device=device)
    b["masked_x"] = mask_inputs(b["x"], b["hidden"])
    return b


def reconstruction(net, z, b):
    pred = checked_decode(net, z)
    ix = b["period_index"]
    components = per_window(
        pred,
        b["target"],
        b["turn_edges"],
        net.period_loss_scales[ix],
        net.period_feature_scales[ix],
        b["x"][..., :4],
    )
    weights = pred.new_tensor(DESIGN["reconstruction_weights"])
    return (components * weights).sum(-1).mean()


def checked_decode(net, z):
    pred = net.decode(z)
    if (
        not torch.isfinite(pred).all()
        or pred.detach().abs().max() > DESIGN["max_readout_log_bp"]
    ):
        raise FloatingPointError("Nonfinite or excessive reconstruction")
    return pred


def difference(net, za, zb, b):
    n = len(za)
    prediction = net.difference(zb - za)
    truth = torch.stack((b["x"][n:, -1, :4], b["x"][:n, 0, :4]), dim=1)
    scale = net.period_feature_scales[b["period_index"][:n]][:, None, :]
    error = F.smooth_l1_loss(prediction / scale, truth / scale, reduction="none")
    # Equal entering/exiting budgets. The outgoing first bar has no in-window gap.
    return 0.5 * (error[:, 0].mean() + error[:, 1, :3].mean())


def vicreg(a, b):
    if len(a) < 2:
        raise ValueError("VICReg cannot be reduced independently on microbatches")
    a, b = a.float(), b.float()
    invariance = (a - b).square().mean()
    variance = (
        sum(
            F.relu(
                DESIGN["similarity_std_target"]
                - (x.var(0, unbiased=False) + 1e-4).sqrt()
            ).mean()
            for x in (a, b)
        )
        / 2
    )
    redundancy = a.new_zeros(())
    for x in (a, b):
        centered = x - x.mean(0)
        cov = centered.T @ centered / (len(x) - 1)
        off = cov - torch.diag_embed(cov.diagonal())
        redundancy = redundancy + off.square().sum() / x.shape[1] / 2
    c = DESIGN["similarity_coefficients"]
    return c[0] * invariance + c[1] * variance + c[2] * redundancy


def similarity(net, z, zm):
    # A/B overlap is not treated as twice as many independent samples.
    n = len(z) // 2
    a, b = net.similarity(z), net.similarity(zm)
    return (vicreg(a[:n], b[:n]) + vicreg(a[n:], b[n:])) / 2


def masked_reconstruction(net, zm, b):
    pred = checked_decode(net, zm)
    hidden = b["hidden"]
    ix = b["period_index"]
    errors = F.smooth_l1_loss(
        local_features(pred) / net.period_feature_scales[ix, None, :],
        b["x"][..., :4] / net.period_feature_scales[ix, None, :],
        reduction="none",
    )
    selected = hidden[..., None].expand_as(errors).clone()
    selected[:, 1:, 3] |= hidden[:, :-1]
    selected[:, 0, 3] = False
    # Equal field budgets; only fields actually hidden (including derived gaps).
    local = ((errors * selected).sum(1) / selected.sum(1).clamp_min(1)).mean(1)
    truth = b["target"][..., 0].diff(dim=1)
    delta = pred[..., 0].diff(dim=1)
    affected = hidden[:, 1:] | hidden[:, :-1]
    scale = net.period_loss_scales[ix, 4:5]
    regression = F.smooth_l1_loss(delta / scale, truth / scale, reduction="none")
    margin = (truth.abs() + EVALUATION["turn_deadband_log_bp"]) / 2
    shortfall = F.relu(margin - truth.sign() * delta) / scale
    turn = b["turn_edges"] & affected
    other = ~b["turn_edges"] & affected
    nt, no = turn.sum(1), other.sum(1)
    m = DESIGN["turn_margin_share"]
    lt = (((1 - m) * regression + m * shortfall) * turn).sum(1) / nt.clamp_min(1)
    lo = (regression * other).sum(1) / no.clamp_min(1)
    edge = torch.where(nt == 0, lo, torch.where(no == 0, lt, (lt + lo) / 2))
    return (0.5 * local + 0.5 * edge).mean()


def subset(b, sl):
    return {k: v[sl] for k, v in b.items()}


def state_values(net, b, chunk):
    if (
        torch.is_autocast_enabled(b["x"].device.type)
        and torch.is_autocast_cache_enabled()
    ):
        raise RuntimeError("Gradient replay requires autocast cache_enabled=False")
    x = torch.cat((b["x"], b["masked_x"]))
    with torch.no_grad():
        return torch.cat(
            [net.encoder(x[i : i + chunk]) for i in range(0, len(x), chunk)]
        )


def task_backward(net, b, states, task, weight, chunk, replay=True):
    """Accumulate one weighted task into parameter .grad, preserving other tasks."""
    leaf = states.detach().requires_grad_(True)
    count = len(b["x"])
    z, zm = leaf[:count], leaf[count:]
    value = states.new_zeros(())
    if task in (0, 3):
        for i in range(0, count, chunk):
            stop = min(count, i + chunk)
            target = subset(b, slice(i, stop))
            term = (
                reconstruction(net, z[i:stop], target)
                if task == 0
                else masked_reconstruction(net, zm[i:stop], target)
            )
            share = (stop - i) / count
            (weight * share * term).backward()
            value += share * term.detach()
    else:
        term = (
            difference(net, z[: count // 2], z[count // 2 :], b)
            if task == 1
            else similarity(net, z, zm)
        )
        (weight * term).backward()
        value = term.detach()
    if (
        leaf.grad is None
        or not torch.isfinite(leaf.grad).all()
        or not torch.isfinite(value)
    ):
        raise FloatingPointError(
            "Invalid task value or state gradient: " + LABELS[task]
        )
    state_grad = leaf.grad.detach()
    if replay:
        replay_encoder(net, b, states, state_grad, chunk)
    return value, state_grad


def replay_encoder(net, b, states, state_grad, chunk):
    x = torch.cat((b["x"], b["masked_x"]))
    for i in range(0, len(x), chunk):
        z = net.encoder(x[i : i + chunk])
        if not torch.equal(z.detach(), states[i : i + chunk]):
            raise RuntimeError("Encoder replay changed; no optimizer update permitted")
        z.backward(state_grad[i : i + chunk])


def full_terms(net, b):
    """Direct graph reference, used in synthetic equivalence checks only."""
    z, zm = net.encoder(b["x"]), net.encoder(b["masked_x"])
    n = len(z) // 2
    return torch.stack(
        (
            reconstruction(net, z, b),
            difference(net, z[:n], z[n:], b),
            similarity(net, z, zm),
            masked_reconstruction(net, zm, b),
        )
    )
