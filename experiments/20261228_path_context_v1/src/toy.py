"""Isolated CPU toy. No file or dataset arguments. Only synthetic examples."""

import copy
import math
import json
import numpy as np
import torch
from torch import nn
from support import seal, ensure

STEPS = 1024
SEEDS = (761, 762)
MODES = ("frozen", "sum", "pair")
HOLD = 2048
K = 256
A = 4093 - K
FACTOR = math.sqrt(4093 / 256)


def gate(b, u, reverse=False):
    """Same sign in both directions. Make the factor in double precision."""
    w = b.double()
    multiplier = 1.0 + torch.sign(w) * u.double()
    return (w / multiplier).float() if reverse else w * multiplier


def serialize(a, changed):
    ensure(a.dtype == torch.float32 and changed.dtype == torch.float64, "precision")
    meta = torch.tensor([64.0, 100.0, 1.0]).expand(len(a), -1)
    raw = torch.cat(
        [
            torch.cat([meta, a], 1).view(torch.uint8),
            changed.contiguous().view(torch.uint8),
        ],
        1,
    )
    packed = raw.numpy().tobytes()
    rr = torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy()).reshape(
        len(a), -1
    )
    m = rr[:, : (A + 3) * 4].contiguous().view(torch.float32)
    ensure(torch.equal(meta, m[:, :3]), "metadata")
    return (
        m[:, 3:].contiguous(),
        rr[:, (A + 3) * 4 :].contiguous().view(torch.float64),
        raw.shape[1],
    )


def different(x, y):
    return int(
        (x.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).sum()
    )


def pressure():
    rng = np.random.default_rng(592)
    sentinels = [
        0,
        1,
        0x80000000,
        0x80000001,
        0x7F7FFFFF,
        0xFF7FFFFF,
        0x00800000,
        0x807FFFFF,
    ]
    words = rng.integers(0, 2**32, size=530000, dtype=np.uint32)
    words = words[(words & 0x7F800000) != 0x7F800000][:524288]
    words[:8] = sentinels
    b = torch.from_numpy(words.view(np.float32)).reshape(-1, K)
    u = torch.from_numpy(rng.uniform(-0.5, 0.5, size=b.shape).astype(np.float32))
    u[0, :8] = torch.tensor([0.5, -0.5] * 4)
    value = gate(b, u)
    read = torch.from_numpy(
        np.frombuffer(value.numpy().tobytes(), dtype="<f8").copy()
    ).reshape_as(value)
    return dict(
        words=b.numel(),
        correct_factor_mismatch=different(b, gate(read, u, True)),
        float32_mismatch=different(b, gate(read.float(), u, True)),
        inverse_off_by_1e_6=different(b, gate(read, u + 1e-6, True)),
    )


def four(x):
    """Synthetic log OHLC, with zero close on the split."""

    def mirror(h):
        return -h[:, :, [0, 2, 1, 3]]

    left, right = x[:, :32], x[:, 32:]
    return torch.stack(
        [
            torch.cat([lhs, rhs], 1)
            for lhs in (left, mirror(left))
            for rhs in (right, mirror(right))
        ],
        1,
    )


def generate(n, gen):
    # Each artificial cell contains four candles. Open at the origin on bar 1.
    def normal(*size):
        return torch.randn(*size, generator=gen)

    mid = normal(n, 64)
    opened = mid + 0.20 * normal(n, 64)
    close = mid + 0.20 * normal(n, 64)
    opened[:, 0] = 0
    close[:, 31] = 0
    high = torch.maximum(opened, close) + 0.20 * normal(n, 64).abs()
    low = torch.minimum(opened, close) - 0.20 * normal(n, 64).abs()
    return torch.stack([opened, high, low, close], -1)


def teacher(x):
    y = x.reshape(-1, 16, 16)
    d = (y[:, :8, None, :, None] - y[:, None, 8:, None, :]).abs().mean((-1, -2))
    d = d - d.mean(-2, keepdim=True)
    m = -0.5 * (d - d.mean(-1, keepdim=True))
    f = y.view(-1, 16, 4, 4).mean(-1)
    f = f - f.mean(-1, keepdim=True)
    t = f[:, :8] @ f[:, 8:].transpose(-1, -2) / 4
    return torch.stack([t, m], dim=1).reshape(-1, 4, 2, 64)


def mix(x):
    return (x[:, 0] - x[:, 1] - x[:, 2] + x[:, 3]) / 4


def change_labels(x):
    # First versus last time cell. Neither early highs nor late lows are trained labels.
    u = (x[:, 2:4, 1].amax(1) > x[:, :2, 1].amax(1)).long()
    v = (x[:, -2:, 2].amin(1) > x[:, -4:-2, 2].amin(1)).long()
    return (2 * u + v).numpy()


class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.point = nn.Linear(16, 64)
        self.out = nn.Linear(128, K, bias=False)
        self.read = nn.Linear(256 + K, 128)
        nn.init.zeros_(self.out.weight)
        nn.init.normal_(self.read.weight, std=0.002)
        nn.init.zeros_(self.read.bias)

    def response(self, projected, mode):
        h = (
            torch.tanh(self.point(projected.reshape(-1, 16, 16)))
            .reshape(-1, 16, 2, 32)
            .transpose(1, 2)
        )
        left, right = h[:, :, :8], h[:, :, 8:]
        if mode == "pair":
            t = left @ right.transpose(-1, -2)
        else:
            # Pair product replaced by an average of separate self-products.
            # Bounded gating can still create interactions. This is not the zero control.
            t = 0.5 * (
                left.square().sum(-1, keepdim=True)
                + right.square().sum(-1)[:, :, None, :]
            )
        return 0.5 * torch.tanh(self.out(t.flatten(1) / math.sqrt(32)))

    def forward(self, a, b, qa, mode):
        proj = a @ qa
        u = self.response(proj, mode)
        value = gate(b, u.detach() if mode == "frozen" else u)
        return self.read(torch.cat([proj, value.float() * FACTOR], 1)).reshape(
            -1, 4, 2, 64
        )


def probe(train, valid, y, t):
    """Independent small affine ridge. Fixed column units, equal weights across cells."""
    w = 1 / (4 * np.bincount(y, minlength=4)[y])
    ans = np.where((y == 0) | (y == 3), 1.0, -1.0)
    x = train.astype(np.float64)
    mean = w @ x
    x -= mean
    gram = x.T @ (w[:, None] * x)
    coeff = np.linalg.solve(
        gram + np.eye(len(gram)) * 0.01 * np.trace(gram) / len(gram), x.T @ (w * ans)
    )
    score = (valid.astype(np.float64) - mean) @ coeff
    correct = np.sign(score) == np.where((t == 0) | (t == 3), 1.0, -1.0)
    cells = [float(correct[t == k].mean()) for k in range(4)]
    return dict(macro=float(np.mean(cells)), by_cell=cells)


@torch.no_grad()
def test_model(net, mode, frame, packets):
    qa = frame[:A]
    values = []
    wrong = 0
    drift = 0.0
    bad = 0
    max_u = 0.0
    errors = np.zeros((4, 2))
    for sample in packets:
        all_read = []
        for x in sample.split(128):
            variants = four(x)
            truth = teacher(variants)
            original = variants.reshape(-1, 256) @ frame.T
            a, b = original[:, :A].contiguous(), original[:, A:].contiguous()
            u = net.response(a @ qa, mode)
            changed = gate(b, u)
            max_u = max(max_u, float(u.abs().max()))
            aa, bb, byte_count = serialize(a, changed)
            u2 = net.response(aa @ qa, mode)
            bad += different(u, u2)
            recovered = gate(bb, u2, True)
            restored = torch.cat([aa, recovered], 1)
            wrong += different(original, restored)
            drift = max(
                drift, float(((restored @ frame) - (original @ frame)).abs().max())
            )
            # Read from persisted values, without inverse or original samples.
            features = torch.cat([aa @ qa, bb.float() * FACTOR], 1)
            all_read.append(features.reshape(len(x), 4, -1)[:, 0])
            if sample is packets[1]:
                y = net.read(features).reshape(len(x), 4, 2, 64)
                for j, z in enumerate(
                    [
                        (mix(truth) - mix(y)),
                        mix(truth),
                        truth[:, 0] - y[:, 0],
                        truth[:, 0],
                    ]
                ):
                    errors[j] += z.double().square().sum((0, 2)).numpy()
        values.append(torch.cat(all_read).numpy())
    score = probe(*values, *[change_labels(x) for x in packets])
    return dict(
        mixed_nse=(errors[0] / errors[1]).tolist(),
        natural_nse=(errors[2] / errors[3]).tolist(),
        mismatched_words=wrong,
        response_drift_words=bad,
        decoder_change=drift,
        max_response=max_u,
        bytes=byte_count,
        transfer=score,
    )


def trial(seed):
    torch.manual_seed(seed)
    frame = torch.linalg.qr(torch.randn(4093, 256), mode="reduced").Q.contiguous()
    qa = frame[:A]
    base = Writer()
    models = {mode: copy.deepcopy(base) for mode in MODES}
    opts = {
        mode: torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        for mode, net in models.items()
    }
    fit = torch.Generator().manual_seed(seed + 100)
    packets = [
        generate(HOLD, torch.Generator().manual_seed(seed + salt))
        for salt in (200, 300)
    ]
    trace = []
    units = (
        teacher(four(generate(512, torch.Generator().manual_seed(seed + 400))))
        .square()
        .mean((0, 1, 3))
        .sqrt()
    )
    ensure(bool((units > 0).all()), "units")
    for step in range(1, STEPS + 1):
        x = four(generate(32, fit))
        target = teacher(x)
        price = x.reshape(-1, 256) @ frame.T
        a, b = price[:, :A].contiguous(), price[:, A:].contiguous()
        for mode, net in models.items():
            opt = opts[mode]
            opt.zero_grad(set_to_none=True)
            pred = net(a, b, qa, mode)
            full = ((pred - target) / units[:, None]).square().mean()
            joint = ((mix(pred) - mix(target)) / units[:, None]).square().mean()
            loss = 0.5 * (full + joint)
            ensure(torch.isfinite(loss).item(), "loss")
            loss.backward()
            grad = net.out.weight.grad
            if mode == "frozen":
                ensure(grad is None, "unfrozen")
            elif step == 1:
                ensure(float(grad.norm()) > 0, "no first variation")
            if step == 1 or step % 256 == 0:
                trace.append(
                    dict(
                        mode=mode,
                        step=step,
                        table=float(full.detach()),
                        mixed=float(joint.detach()),
                        writer_grad=float(grad.norm()) if grad is not None else 0.0,
                    )
                )
            opt.step()
    tests = {k: test_model(net, k, frame, packets) for k, net in models.items()}
    gain = tests["pair"]["transfer"]["macro"] - tests["frozen"]["transfer"]["macro"]
    return dict(
        seed=seed,
        trace=trace,
        units=units.tolist(),
        tests=tests,
        transfer_gain=gain,
        labels=[np.bincount(change_labels(x)).tolist() for x in packets],
        qualifies=bool(
            tests["pair"]["mixed_nse"][0] <= 0.80
            and tests["pair"]["mixed_nse"][0] < tests["sum"]["mixed_nse"][0]
            and gain >= 0.03
            and all(
                a < b
                for a, b in zip(
                    tests["pair"]["natural_nse"], tests["frozen"]["natural_nse"]
                )
            )
            and all(
                q["mismatched_words"] == q["response_drift_words"] == 0
                and q["bytes"] == 17408
                for q in tests.values()
            )
        ),
    )


if __name__ == "__main__":
    digest = seal()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    stress = pressure()
    output = [trial(seed) for seed in SEEDS]
    print(
        json.dumps(
            dict(
                release=digest,
                stress=stress,
                experiments=output,
                qualifies=all(q["qualifies"] for q in output)
                and stress["correct_factor_mismatch"] == 0,
            ),
            allow_nan=False,
            indent=2,
        )
    )
