"""CPU-only event objective experiment. No real market, price decoder, or reversal labels."""

import torch
from src.events import HEAD, change_error, interval_targets, response_error
from src.train import create


def pairs(seed, n=8, test=False):
    rng = torch.Generator().manual_seed(seed)

    def sample(*shape):
        return torch.rand(*shape, generator=rng, dtype=torch.float64)

    rows = []
    for what in range(3):
        for j in range(n):
            # Log-price coordinates. Pair shares perturbation, amplitude, phase and endpoints.
            base = 0.50 + (sample(64) - 0.5) * 0.055
            height = 0.23 + 0.11 * sample(1)
            shift = (j % 2) * 2 + 1 if test else (j % 3) * 2
            for side in (0, 1):
                close = base.clone()
                close[0] = 0.45
                close[-1] = 0.50
                i = 4 + shift
                k = 33 + shift
                if what == 0:
                    sign = 1 if side else -1
                    close[i : i + 4] = 0.5 + sign * height
                    close[k : k + 4] = 0.5 - sign * height
                if what == 1:
                    close[i : i + 2 + side] = 0.5 + height
                    close[k : k + 3 - side] = 0.5 + height
                if what == 2:
                    for pos in (i, k):
                        if side:
                            close[pos : pos + 2] = 0.5 + height
                            close[pos + 4 : pos + 6] = 0.5 + height
                            close[pos + 8 : pos + 10] = 0.5 + height
                        else:
                            close[pos + 2 : pos + 8] = 0.5 + height
                op = torch.cat([close[:1], close[:-1]])
                high = torch.maximum(op, close)
                low = torch.minimum(op, close)
                high[0] = 0.88
                low[25] = 0.0
                high[58] = 1.0
                rows.append(torch.stack([op, high, low, close], -1))
    return 100.0 * torch.stack(rows)


def per_row(net, x):
    z = net.encoder.interval(x)
    truth = interval_targets(x)
    out = net.events(z[:, :192]).split([w * 2 for w in HEAD], -1)
    err = torch.stack(
        [(v - t).square().mean(-1) for v, t in zip(out, truth, strict=True)], 1
    )
    swapped = torch.stack(
        [
            (v - t.reshape(-1, 2, t.size(-1)).flip(1).flatten(0, 1)).square().mean(-1)
            for v, t in zip(out, truth, strict=True)
        ],
        1,
    )
    return z, err, swapped


@torch.no_grad()
def report(net):
    x = pairs(999, n=24, test=True)
    z, loss, alt = per_row(net, x)
    diff = (alt - loss).mean(1).reshape(3, -1, 2).sum(2)

    # Readout-free nearest class by mean of normalized states built from unseen training offsets.
    def embedded(z):
        return torch.nn.functional.normalize(z[:, :192], dim=1).reshape(3, -1, 2, 192)

    proto = embedded(net.encoder.interval(pairs(7501, 16))).mean(1)
    pred = (
        embedded(z)
        @ (torch.nn.functional.normalize(proto, dim=2).transpose(1, 2)[:, None])
    )
    correct = (pred.argmax(-1) == torch.arange(2)).float().mean((1, 2))
    return dict(
        held_error=loss.mean().item(),
        paired=(diff > 0).sum(1).tolist(),
        centroid=correct.tolist(),
    )


def run(seed, steps=192):
    torch.set_num_threads(3)
    net, opt = create("event", seed, torch.device("cpu"))
    print(seed, 0, report(net), flush=True)
    for step in range(1, steps + 1):
        x = pairs(200 + step, n=3)
        opt.zero_grad(set_to_none=True)
        z = net.encoder.interval(x)
        target = interval_targets(x)
        out = net.events(z[:, :192]).split([2 * w for w in HEAD], -1)

        def method(i, y, t):
            e = response_error(y, t)
            if i != len(HEAD) - 1:
                return e
            return 0.7 * e + 0.3 * change_error(y[::2], y[1::2], t[::2], t[1::2])

        loss = torch.stack(
            [method(i, y, t) for i, (y, t) in enumerate(zip(out, target, strict=True))]
        ).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 64 == 0:
            print(seed, step, report(net), flush=True)


if __name__ == "__main__":
    for seed in (42, 43):
        run(seed)
