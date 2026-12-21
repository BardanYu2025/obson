"""Fixed clock-block split inside calibration. Development is never used for curves."""

from types import SimpleNamespace
import numpy as np
import torch
from .data import gather, digest
from .identity import CFG
from .questions import Questions
from .measure import readers, apply, metrics, group, tasks
from .evaluate import reduce_price


def schedule(ca):
    b = ca.p.block
    unique = np.unique(b)
    assert len(unique) >= 2
    boundary = unique[len(unique) // 2]
    off = np.arange(CFG["curve_stride"] - 1, 224, CFG["curve_stride"])
    fit = np.flatnonzero(b < boundary)
    hold = np.flatnonzero(b >= boundary)
    assert b[fit].max() < b[hold].min()
    return fit, hold, off


def labels(ca, rows, off):
    return SimpleNamespace(
        **{
            k: getattr(ca, k)[rows[:, None], off]
            for k in ("y", "dir", "order", "quiet", "solo", "repeated")
        }
    )


def support(ca):
    fit, hold, off = schedule(ca)
    info = dict(offsets=off.tolist())
    for name, ids in (("fit", fit), ("held", hold)):
        t = labels(ca, ids, off)
        counts = [np.bincount(y[y >= 0], minlength=k).tolist() for y, k in tasks(t)]
        if min(map(min, counts)) <= 0 or not np.any(t.quiet[..., None] & (t.y == 0)):
            raise ValueError(("empty curve class", counts))
        info[name] = dict(
            ids=digest(ids.astype("i8")),
            pairs=len(ids),
            blocks=np.unique(ca.p.block[ids]).tolist(),
            counts=counts,
            quiet=int(np.sum(t.quiet[..., None] & (t.y == 0))),
        )
    return info


def view(ca, rows, off, device):
    t = labels(ca, rows, off)
    ids, offsets = np.broadcast_arrays(rows[:, None], off)
    q = torch.tensor(ca.p.q, device=device)
    x = gather(
        q,
        torch.tensor(ids.flatten(), device=device),
        torch.tensor(offsets.flatten(), device=device),
    )
    assert len(x) == t.dir.size
    return x, t


def skill(a, b):
    return 1 - a / b if b > 0 else None


@torch.no_grad()
def project(net, data, prices):
    x, t = data
    out = []
    acc = x.new_zeros(6, dtype=torch.float64)
    for part in x.split(448 * CFG["eval_pairs"]):
        assert len(part) % 2 == 0
        z = net(part, True)
        r = net.read(z)
        out.append(r)
        if prices:
            ordinary, ctx = reduce_price(net, part, z, r, True)
            acc[:4] += ordinary.double() * len(part)
            acc[4:] += ctx.double().sum(0)
    values = torch.cat(out).reshape(*t.dir.shape, 32).cpu().numpy()
    a, b, c, d, e, f = acc.tolist()
    return values, dict(delta=skill(a, b), path=skill(c, d), context=skill(e, f))


class Watch:
    def __init__(self, train, stream, ca, device):
        fit, hold, off = schedule(ca)
        self.fit = view(ca, fit, off, device)
        self.held = view(ca, hold, off, device)
        s = stream[: CFG["train_probe_steps"]].reshape(-1, 5)
        # Use the exact training windows, not arbitrary neighbours.
        t = Questions(train.sub(s[:, 0]))
        self.train = view(t, np.arange(len(s)), s[:, 1:2], device)

    @torch.no_grad()
    def snapshot(self, net):
        a, _ = project(net, self.fit, False)
        coeff = readers(a, self.fit[1])
        learned = readers(a[..., :30], self.fit[1])
        ans = {}
        for name, data in (("train", self.train), ("held", self.held)):
            x, p = project(net, data, True)
            t = data[1]
            all_rows = np.ones(len(t.dir), bool)
            p.update(group(metrics([apply(x, r) for r in coeff], t), all_rows))
            pure = group(metrics([apply(x[..., :30], r) for r in learned], t), all_rows)
            p.update({"learned_" + k: v for k, v in pure.items()})
            ans[name] = p
        return ans
