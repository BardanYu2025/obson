"""Optional CPU-only synthetic direction stress test. No market observations."""

import json
import torch
from src.train import update
import numpy as np
from src.matrix import Matrix
from src.data import batch
from src.evaluate import reduce_price
from src.safeguards import regress
from src.identity import CFG

torch.set_num_threads(1)


def beats(seed):
    rng = np.random.default_rng(seed)
    n = 64
    x = np.zeros((n, 2, 735, 4), "f4")
    # square-root history + bidirectional steps, independent endpoint
    r = rng.choice([-1, 1], size=(n, 2, 1)) * rng.choice(
        [20, 70, 150, 300], size=(n, 2, 1)
    )
    x[:, :, :511, 0] = r + rng.integers(-20, 21, (n, 2, 511))
    x[:, :, 511, 0] = rng.choice([-100, -300, 100, 300], size=(n, 2))
    x[:, :, :, 1] = 0
    x[:, :, :, 2] = np.maximum(-x[:, :, :, 0], 0) + 30
    x[:, :, :, 3] = np.maximum(x[:, :, :, 0], 0) + 30
    return torch.tensor(x)


def spec(i):
    return torch.tensor([[(i * 16 + j) % 64, 0, 256, 32, 7] for j in range(16)])


@torch.no_grad()
def measure(net, x):
    z = net(x, True)
    a, b = reduce_price(net, x, z, net.read(z), True)
    return [
        float(1 - a[0] / a[1]),
        float(1 - a[2] / a[3]),
        float(1 - b[:, 0].sum() / b[:, 1].sum()),
    ]


fix = []
for seed in CFG["seeds"]:
    trial = Matrix(seed, torch.device("cpu"))
    net, opt = trial.nets["D"], trial.opts["D"]
    print([sum(p.numel() for p in ps) for ps in net.parts()])
    print(regress(net))
    q = beats(seed)
    ev = beats(2000)[:, :, :512, :].flatten(0, 1)
    out = {"seed": seed, "start": measure(net, ev)}
    log = []
    for i in range(256):
        row, _ = update(net, opt, batch(q, spec(i)), (True, True))
        log.append(row)
        if (i + 1) in (32, 128, 256):
            out[str(i + 1)] = measure(net, ev)
    out["share"] = np.mean(np.asarray(log)[:, 16:21], 0).tolist()
    out["err"] = max(v[56] for v in log)
    fix.append(out)
    print(out, flush=True)
print(json.dumps(fix, allow_nan=False))
