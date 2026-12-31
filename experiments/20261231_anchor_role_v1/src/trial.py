"""Frozen artificial parent. One shared directional attention and one saved content."""

from pathlib import Path
import sys, math, time, hashlib
import numpy as np
import torch
from torch import nn
from base import ROOT, sha, read, ensure, save
from network import Screen, D, N
from model import CONTENT
from paths import tape, raw
from role import tables, roles, unseen, select, local


def verify():
    for name, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / name) == h, name)
    return sha(ROOT / "release.json")


def restore(folder, seed):
    meta = read(ROOT / "configs/parents.json")[str(seed)]
    path = folder / f"{seed}-warm.pt"
    ensure(sha(path) == meta["checkpoint"], "synthetic parent")
    weights, _ = torch.load(path, weights_only=True, map_location="cpu")
    for name in ("beta", "adjust"):
        ensure(torch.count_nonzero(weights.pop(name)) == 0, "unused control")
    net = Screen()
    net.load_state_dict(weights, strict=True)
    for layer in net.encoder:
        layer.router.requires_grad_(False)
    return net


def fingerprint(net, head):
    return hashlib.sha256(
        b"".join(
            t.detach().numpy().tobytes() for m in (net, head) for t in m.parameters()
        )
    ).hexdigest()


def basic(q, net, mats):
    x = raw(q)
    z = net.write(x, mats)[0]
    return z, x


def basis(h, c):
    # h is the unpacked identity (content x time x width).
    x = torch.einsum("bc,ctd->btd", c[0], h)
    v = torch.linalg.lstsq(
        x.flatten(0, 1).double(), c[1][..., 3].flatten().double(), driver="gelsd"
    ).solution
    u = h.double() @ v
    q, r = torch.linalg.qr(u)
    ensure(torch.diag(r).abs().min() > 1.0e-6, "rank")
    return u.float(), q.float()


class Write(nn.Module):
    def __init__(self, h, u, q):
        super().__init__()
        self.register_buffer("u", u)
        self.register_buffer("q", q)
        self.register_buffer("back", h.flatten(1))
        self.edge = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 17))
        self.out = nn.Linear(32, D, bias=False)
        pos = torch.arange(N)[:, None]
        key = torch.cat([torch.arange(N - d) for d in [1, 2]])
        end = torch.cat([torch.arange(d, N) for d in [1, 2]])
        self.register_buffer("side", torch.stack([end < pos, key > pos], 1))
        self.register_buffer("key", key)
        self.register_buffer("end", end)

    def shift(self, c, arm):
        s = c @ self.u
        d = s[:, None, :] - s[:, :, None]
        x = self.edge(torch.stack([d[:, :, self.key], d[:, :, self.end]], -1))
        mask = self.side
        if arm == "U":
            mask = mask.any(1, keepdim=True).expand_as(mask)
        logits = x[:, :, None, :, 0] * (0 if arm == "E" else 1)
        weights = logits.masked_fill(~mask, -1.0e9).softmax(-1) * mask
        value = (weights @ x[..., 1:]).flatten(2)
        b = self.out(value).tanh().flatten(1) @ self.back.T
        return (b - (b @ self.q) @ self.q.T) * (0 if arm == "P" else 1)

    def forward(self, c, arm):
        return c + self.shift(c, arm)

    def inverse(self, z, arm):
        return z - self.shift(z, arm)


class Read(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.register_buffer(
            "selected", h[:, N // 4 : 3 * N // 4].flatten(1).contiguous()
        )
        self.score = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 18))

    def forward(self, z):
        x = (z @ self.selected).reshape(len(z), N // 2, D)
        return self.score(x).reshape(len(z), N // 2, 2, 9).softmax(-1)


def edit(t):
    # Every 4-bar excursion starts and ends at 10000.
    block = t.reshape(len(t), 8, 4, 4).clone()
    block = block - (block[:, :, :1, :1] - 10000)
    block[:, :, 0, 3] = 10000.0
    block[:, :, -1, 3] = 10000.0
    block[:, :, -1, 1] = block[:, :, -1, 1].clamp_min(10000.0)
    block[:, :, -1, 2] = block[:, :, -1, 2].clamp_max(10000.0)
    z = block.flatten(1, 2)
    change = block[:, [0, 5, 6, 3, 4, 1, 2, 7]].flatten(1, 2)
    hold = block[:, [0, 2, 1, 3, 4, 6, 5, 7]].flatten(1, 2)
    return torch.cat([z, change, hold])


def paired(writer, reader, net, mats, arm, n):
    x = edit(tape(n, 763864))
    truth = tables(x[:, :, 3].numpy())
    out = []
    for q in x.split(64):
        z, _ = basic(q, net, mats)
        out.append(reader(writer(z, arm)).numpy())
    pred = np.concatenate(out)
    # anchor index 15 (zero based), identically fixed along with its 7 neighbors.
    y, h = (v[:, 7] for v in (truth, pred))
    a, b, c = np.split(y, 3)
    f, g, k = np.split(h, 3)
    ensure(np.array_equal(a, c) and np.isfinite(h).all(), "hold")
    return dict(
        needed=float(((b - a) ** 2).sum() / n),
        err=float((((b - a) - (g - f)) ** 2).sum() / n),
        change_count=int(np.any(a != b, axis=(1, 2)).sum()),
        hold=float(((f - k) ** 2).sum() / n),
    )


@torch.no_grad()
def evaluate(writer, reader, net, mats, arm, n, start, full):
    q = tape(n, start)
    target = tables(q[:, :, 3].numpy())
    transfer = unseen(q.numpy())
    result = {}
    errors = []
    by = {}
    for tt in q.split(64):
        c, x = basic(tt, net, mats)
        z = writer(c, arm)
        back = writer.inverse(z, arm)
        y = net.readback(c, mats)
        y2 = net.readback(back, mats)
        errors.append(
            [
                float((z - c).norm(dim=1).max()),
                float((back - c).abs().max()),
                float((y - y2).abs().max()),
                float((y - x).abs().mean()),
                float((y2 - x).abs().mean()),
            ]
        )
        for key, row in dict(
            model=reader(z).numpy(),
            uniform=reader(writer(c, "E") if arm == "T" else z).numpy(),
            address=tables((c @ writer.u).numpy()),
            decoder=tables(y[..., 3].numpy()),
        ).items():
            by.setdefault(key, []).append(row)
    vals = np.asarray(errors)
    result["precision"] = vals.max(0)[:3].tolist() + vals.mean(0)[3:].tolist()
    sel = {}
    for key, v in by.items():
        estimate = np.concatenate(v)
        risk = ((estimate - target) ** 2).sum(-1).mean((1, 2))
        result[key] = dict(
            mse=float(risk.mean()),
            by_family=[float(risk[k::4].mean()) for k in range(4)],
        )
        if full:
            result[key]["errors"] = risk.tolist()
        sel[key] = roles(estimate)
    sel.update(width=local(q.numpy()), oracle=transfer, price=roles(target))
    scores = {k: select(v, transfer) for k, v in sel.items()}
    den = scores["oracle"][:, :2].sum(0)
    result["use"] = {
        k: (v.sum(0) / np.tile(den, 2)).tolist() for k, v in scores.items()
    }
    if full:
        result["per_use"] = {k: v.tolist() for k, v in scores.items()}
        result["paired"] = paired(writer, reader, net, mats, arm, 1024)
    return result


def run(folder, seed, arm, path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ensure(
        seed in (873, 874) and arm in ("P", "U", "E", "T") and not path.exists(),
        "identity",
    )
    torch.manual_seed(seed)
    release = verify()
    net = restore(folder, seed).eval().requires_grad_(False)
    mats = net.joint.matrices()
    h = net.joint.unpack(torch.eye(CONTENT), mats)
    u, q = basis(h, basic(tape(512, 751000), net, mats))
    w = Write(h, u, q)
    r = Read(h)
    start = fingerprint(w, r)
    opt = torch.optim.AdamW(
        [dict(params=w.parameters()), dict(params=r.parameters())],
        weight_decay=0.01,
        foreach=False,
    )
    curve = {}
    identity = hashlib.sha256()
    begin = time.perf_counter()
    for i in range(2049):
        if i:
            a = tape(32, 752000 + i)
            identity.update(a.numpy().tobytes())
            c, _ = basic(a, net, mats)
            y = torch.from_numpy(tables(a[:, :, 3].numpy())).float()
            opt.zero_grad(set_to_none=True)
            p = r(w(c, arm))
            loss = (y - p).square().sum(-1).mean()
            ensure(torch.isfinite(loss), "loss")
            loss.backward()
            for group in opt.param_groups:
                group["lr"] = 0.002 * (0.55 + 0.45 * math.cos(i * math.pi / 2048))
                torch.nn.utils.clip_grad_norm_(
                    group["params"], 1, error_if_nonfinite=True
                )
            opt.step()
        if i in (0, 128, 512, 1024, 1536, 2048):
            row = evaluate(w, r, net, mats, arm, 256, 763861, False)
            curve[i] = row
            print(i, row["model"]["mse"], row["precision"], flush=True)
    save(
        path,
        dict(
            seed=seed,
            arm=arm,
            release=release,
            parent=sha(folder / f"{seed}-warm.pt"),
            init=start,
            identity=identity.hexdigest(),
            parameters=[sum(p.numel() for p in v.parameters()) for v in [w, r]],
            seconds=time.perf_counter() - begin,
            curve=curve,
            scores=evaluate(w, r, net, mats, arm, 2048, 763862, True),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
