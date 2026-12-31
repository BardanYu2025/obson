import sys, math, hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from record import restore, repeat, source, Change, objective
from paths import raw, tape
from quiz import episodes, retrieval, order, level
from base import ROOT, ensure, save, sha


def local(x):
    p = x.reshape(-1, 4, 8, 4).double()
    c = p[..., 3]
    d = c - p[..., 0]
    mid = p[..., 1:3].mean(-1)

    def compare(a):
        u = F.normalize(a, dim=-1)
        i, j = torch.triu_indices(4, 4, 1)
        s = (u @ u.transpose(1, 2))[:, i, j]
        f = s[:, :3] + s[:, 3:].flip(-1)
        return f - f.mean(1, keepdim=True)

    return dict(
        price=x.flatten(1),
        increments=compare(d),
        path=compare(mid - mid.mean(-1, keepdim=True)),
        net=compare((c[:, :, -1] - p[:, :, 0, 0])[..., None]),
    )


def scores(z, detail=True):
    r = retrieval(z)
    values = r.pop("episode")
    if detail:
        r["by_set"] = values.tolist()
    return r


@torch.no_grad()
def protect(net, arm, x, z, change, m):
    stored = change(z, m)
    restored = change.undo(stored, m)
    if arm == "R":
        pred = restored[:, :128].reshape_as(x)
        old = x
    else:
        mats = net.joint.matrices()

        def full(u):
            return torch.cat([net.readback(i, mats) for i in u.split(128)])

        pred = full(restored)
        old = full(z)
    delta = abs(old - pred)
    eps = abs(z - restored).max()
    return dict(
        max_vector=eps.item(),
        max_ohlc=delta.max().item(),
        max_wick=(delta[..., 1:3]).max().item(),
        max_old=delta[:, :8].max().item(),
        mae=abs(x - pred).mean().item(),
        prior=abs(x - old).mean().item(),
        max_angle_error=abs(m[0] @ m[0].transpose(-1, -2) - change.eye).max().item(),
    )


def main(parent, out, seed, arm):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    ensure(
        arm in ("B", "L", "S", "R") and seed in (873, 874) and not out.exists(),
        "identity",
    )
    net = restore(parent, seed)
    x = repeat(256, 700000)
    rep = Change(source(net, x, arm), arm == "L")
    opt = torch.optim.AdamW(
        [dict(params=[rep.skew]), dict(params=[rep.bend, rep.gain])],
        weight_decay=0.0,
        foreach=False,
    )
    test = raw(tape(512, 710001))
    ztest = source(net, test, arm)
    probe = repeat(96, 710002)
    zprobe = source(net, probe, arm)
    h = hashlib.sha256()

    def state():
        return hashlib.sha256(
            b"".join(v.numpy().tobytes() for v in rep.state_dict().values())
        ).hexdigest()

    row = dict(
        seed=seed,
        arm=arm,
        parent=sha(parent / f"{seed}-warm.pt"),
        release=sha(ROOT / "release.json"),
        init=state(),
        curve={},
    )
    for i in range(1537):
        if i:
            x = repeat(6, 720000 + i)
            h.update(x.numpy().tobytes())
            z = source(net, x, arm)
            opt.zero_grad(set_to_none=True)
            for group, lr in zip(opt.param_groups, (0.001, 0.012)):
                group["lr"] = lr * (0.55 + 0.45 * math.cos(math.pi * i / 1536))
            loss = objective(rep(z, rep.maps()), 730000 + i, arm == "S")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                rep.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
        if i in (0, 128, 512, 1024, 1536):
            with torch.no_grad():
                m = rep.maps()
                r = protect(net, arm, test, ztest, rep, m)
                sc = scores(rep(zprobe, m), False)
                row["curve"][i] = dict(
                    protection=r,
                    source=sc,
                    loss=objective(rep(zprobe, m), 0, False).item(),
                )
                print(seed, arm, i, sc["avg"], r["max_ohlc"], flush=True)
    row["data"] = h.hexdigest()
    row["end"] = state()
    row["evaluation"] = {}
    with torch.no_grad():
        for label, x in [
            ("source", repeat(512, 740001)),
            ("order", raw(episodes(512, 740003, order))),
            ("level", raw(episodes(512, 740005, level))),
        ]:
            v = source(net, x, arm)
            features = local(x)
            features.update(
                parent=v, white=(v.double() - rep.mu) @ rep.white, final=rep(v, m)
            )
            row["evaluation"][label] = {k: scores(y) for k, y in features.items()}
    save(out, row)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
