"""A deliberately solvable case: observations with identical old OHLC and opposite offsets."""

import torch
import json
from src.fit import create
from src.reader import RANGES, TREE, objectives, rebuild
from src.identity import CFG


def data(g, n):
    r = torch.randn(n, 512, generator=g) * 3
    r[:, 1::7] = 0.0
    c = r.cumsum(1)
    o = c - r
    prices = torch.stack(
        [o, torch.maximum(o, c) + 1, torch.minimum(o, c) - 1, c], -1
    ).repeat(2, 1, 1)
    b = torch.randn(n, 16, generator=g) * 6
    ends = torch.cat([b, -b], 0).cumsum(1)
    target = rebuild(prices, ends, torch.zeros_like(prices[:, :, 3]))
    features = torch.zeros(n * 2, 32, 256, dtype=torch.float16)
    u = torch.nn.functional.pad(ends, (1, 0))
    for i, (a, b) in enumerate(RANGES):
        features[:, TREE[i], 0] = ((u[:, b] - u[:, a]) / ((b - a) ** 0.5 * 6)).half()
    return features, prices, target


def demo(seed):
    g = torch.Generator().manual_seed(seed + 8000)
    test = data(g, 32)
    nets, opts = create(seed, torch.device("cpu"))
    for _ in range(96):
        z, base, y = data(g, 8)
        for k, net in nets.items():
            opt = opts[k]
            opt.zero_grad()
            loss = objectives(net(z, base), base, y)
            (loss @ loss.new_tensor(CFG["loss_weights"])).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    with torch.no_grad():
        z, base, y = test

        def measure(v):
            e = abs(v - y)
            return dict(mae=float(e.mean()), knots=float(e[:, [255, 511], 3].mean()))

        scores = dict(unchanged=measure(base))
        for k, net in nets.items():
            scores[k] = measure(net.eval()(z, base)[0])
        scores["repinned"] = measure(nets["free"](z, base, pin_at_inference=True)[0])
        return scores


if __name__ == "__main__":
    torch.set_num_threads(3)
    print(json.dumps({str(s): demo(s) for s in CFG["seeds"]}))
