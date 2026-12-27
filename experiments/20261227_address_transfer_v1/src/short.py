"""Reuse only the audited, price-trained *synthetic* small witnesses."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .short_model import Model, N, relative
from .questions import candidates, switched
from .artificial import fit
from .measure import count4, write


def gen(n, seed):
    # Continuous prices in log bp. Four regimes of variable pace. Flat bodies and gaps allowed.
    rng = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.rand(*shape, generator=rng)

    def integer(low, high):
        return torch.randint(low, high, (n, N), generator=rng)

    def persist(v):
        return v.repeat_interleave(N // 4, dim=1)

    drift = persist(torch.randint(-1, 2, (n, 4), generator=rng))
    pace = persist((rnd(n, 4) * 2 - 1).exp())
    factor = pace * (rnd(n, 1) * 2 - 1).exp()
    body = (drift + integer(-2, 3)) * factor
    gap = integer(-2, 3) * (integer(0, 8) == 0) * factor
    gap[:, 0] = 0
    c = (gap + body).double().cumsum(1)
    o = c - body
    h = torch.maximum(o, c) + integer(0, 4) * factor
    low = torch.minimum(o, c) - integer(0, 4) * factor
    return torch.stack((o, h, low, c), -1)


def raw(log):
    return 1000 * (log.double() / 1e4).exp()


def norm(log):
    return relative(raw(log), torch.full((len(log),), N))


def checksum(net):
    b = hashlib.sha256()
    for x in net.state_dict().values():
        b.update(x.detach().contiguous().numpy().tobytes())
    return b.hexdigest()


def sample():
    # Remove floating-point tie artefacts before choosing any addresses.
    base = gen(65536, 680442).numpy().round(6)

    def good(x):
        _, _, h, low = candidates(x)
        return (h | low).any(1)

    ids = np.flatnonzero(good(base[:, :8]) & good(base[:, -8:]))[:512]
    if not len(ids):
        raise ValueError("no artificial mother")
    x = base[ids]
    versions = []
    for j in range(4):
        y = x.copy()
        for bit, seg in enumerate([slice(0, 8), slice(24, 32)]):
            if j & (1 << bit):
                ix, alt = switched(x[:, seg])
                assert len(ix) == len(ids)
                y[:, seg] = alt
        versions.append(y)
    return torch.from_numpy(np.stack(versions, 1).reshape(-1, N, 4))


@torch.no_grad()
def features(net, log):
    chunks = {}
    mats = net.joint.matrices()
    for row in log.split(64):
        x, mask, _, _ = norm(row)
        h = net.hidden(x, mask)
        c = net.joint.pack(h, mats).contiguous()
        saved = torch.from_numpy(
            np.frombuffer(c.numpy().tobytes(), dtype="<f4").copy()
        ).view_as(c)
        feat = {"raw": x, "before": h, "unpack": net.joint.unpack(saved, mats)}

        def capture(tag):
            def observe(_module, _args, out):
                feat[tag] = out

            return observe

        hooks = [
            net.reader[i - 1].register_forward_hook(capture(str(i))) for i in (3, 6)
        ]
        try:
            y = net.decode(saved, mats, mask)
        finally:
            for hook in hooks:
                hook.remove()
        feat["decoded"] = y[..., 1:3]
        for k, v in feat.items():
            if not v.isfinite().all():
                raise ValueError("invalid view")
            chunks.setdefault(k, []).append(v.double())
    return {k: torch.cat(v) for k, v in chunks.items()}


def facts(score):
    a = torch.stack([score[:, :8], score[:, -8:]], dim=1) * torch.tensor([1.0, -1.0])
    unique = (a == a.amax(2, keepdim=True)).sum(2).eq(1).all(-1)
    ix = a.argmax(2)
    return ((ix[..., 0] - ix[..., 1]).sign() * unique).reshape(-1, 4, 2).numpy()


def diagnostic(scores, log):
    truth = facts(log[..., 1:3])
    assert not truth.sum(1).any()
    v = count4(truth, facts(scores))

    def adjacent(x):
        return torch.cat([x[:, :8].diff(dim=1), x[:, -8:].diff(dim=1)], dim=1)

    y = adjacent(log[..., 1:3]).sign()
    v["adjacent"] = float((adjacent(scores) * y > 0)[y != 0].double().mean())
    return v


def check(seed, ref, cal, exam, out):
    file = Path(ref["file"])
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ref["sha256"]:
            raise ValueError("artificial archive mismatch")
    torch.manual_seed(int(seed))
    model = Model().eval()
    initial = features(model, cal)["unpack"], features(model, exam)["unpack"]
    model.load_state_dict(
        torch.load(file, map_location="cpu", weights_only=True)["net"]
    )
    assert checksum(model) == ref["net"]
    train = features(model, cal)
    test = features(model, exam)
    train["initial"], test["initial"] = initial
    lab = cal[:, 8:24, 1:3].diff(dim=1).sign().reshape(-1, 2)
    result = {"decoded": diagnostic(test["decoded"], exam)}
    probes = {}
    for k, h in train.items():
        if k == "decoded":
            continue
        d = h[:, 8:24].diff(dim=1).reshape(-1, h.size(-1))
        w, details = fit(F.normalize(d, dim=1), lab)
        probes[k] = w.numpy()
        score = test[k] @ w
        result[k] = dict(**diagnostic(score, exam), fit=details)
        if k == "unpack":
            result["wrong"] = diagnostic(
                torch.cat([score[:, 8:16], score[:, 16:24]], 1), exam
            )
    assert checksum(model) == ref["net"]
    path = out / f"short-{seed}.npz"
    with path.open("xb") as f:
        np.savez(f, **probes)
    with np.load(path, allow_pickle=False) as f:
        assert all(np.array_equal(v, f[k]) for k, v in probes.items())
    return dict(scores=result, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = Path(sys.argv[1])
    meta = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/synthetic.json").read_text()
    )
    calibration = gen(1024, 680441).round(decimals=6)
    test_rows = sample()
    write(
        folder / "short.json",
        {s: check(s, v, calibration, test_rows, folder) for s, v in meta.items()},
    )
