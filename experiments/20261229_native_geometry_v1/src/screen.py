"""No scoring networks. Only the two old artificial models are whitelisted."""

import torch, math, hashlib, sys, json, time
import numpy as np
from pathlib import Path
from torch.nn import functional as F
from checks import ROOT, seal, sha, ensure
from model import Model, CONTENT, N, relative
from artificial import walk, Axis, score_price
from geometry import TRAIN, EVAL, two_views, orbit, contrast, signed_margin, loss, shape

S = 8192
COUNT = 12288
DRAWS = 2048


def load(folder, seed, name):
    path = folder / f"level-{seed}" / (name + ".pt")
    digest = json.loads((ROOT / "configs/assets.json").read_text())[str(seed)][name]
    ensure(sha(path) == digest, "unrecognized synthetic asset")
    return torch.load(path, weights_only=True, map_location="cpu")


def generate(size, seed, shock=False):
    x = walk(size, seed)
    if shock:
        g = torch.Generator().manual_seed(800000 + seed)
        gaps = torch.randint(-7, 8, (size, N), generator=g) * (
            torch.rand((size, N), generator=g) < 0.33
        )
        gaps[:, 0] = 0
        x = x + gaps.cumsum(1).unsqueeze(-1)
    return x


def parents(size, seed, shock=False):
    a, b = generate(2 * size, seed, shock).chunk(2)
    return two_views(torch.cat([a, b + a[:, -1:, 3:]], 1))


class Bridge:
    def __init__(self, folder, seed):
        self.net = Model()
        self.net.load_state_dict(load(folder, seed, "parent"))
        self.net.eval().requires_grad_(False)
        self.mats = self.net.joint.matrices()

    @torch.no_grad()
    def encode(self, q):
        x = q.reshape(-1, N, 4)
        parts = []
        for t in x.split(256):
            prices = 100 * torch.exp(t.double() / 1e4)
            length = torch.full((len(t),), N)
            r = self.net.record(prices, length, self.mats)
            raw = F.pad(relative(prices, length)[0].flatten(1), (0, CONTENT - N * 4))
            parts.append(torch.cat([r, raw], 1))
        return torch.cat(parts).reshape(*q.shape[:-2], 3 + 2 * CONTENT)

    @torch.no_grad()
    def decode(self, c):
        return torch.cat(
            [
                (1e4 * torch.log(self.net.recover(t, self.mats) / 100)).float()
                for t in c.split(256)
            ]
        )


def split(rec):
    return rec.split((3, CONTENT, CONTENT), -1)


def scale(x):
    mu = x.mean(0)
    return mu, (x - mu).square().mean().sqrt()


def restore(data):
    a = Axis()
    a.load_state_dict(data["weights"])
    return (data["avg"], data["rms"]), a.eval().requires_grad_(False).matrices()


def project(x, p):
    if p is None:
        return x
    (m, r), mat = p
    return Axis.write((x - m) / r, mat)


def win(a):
    return (a.sign() + 1) / 2


def fit(x, arm, seed, out):
    torch.manual_seed(seed + 60000)
    layer = Axis()
    opt = torch.optim.Adam(layer.parameters(), lr=0.003, foreach=False)
    gen = torch.Generator().manual_seed(seed + 70000)
    # Only training originals for the common coordinate origin and unit.
    mu, r = scale(x[:, :, 0].flatten(0, 1))
    base = (x - mu) / r
    epochs, bs = 16, 128
    steps = epochs * len(x) // bs
    log = []
    t = 0
    h = hashlib.sha256()
    for epoch in range(epochs):
        epoch_values = []
        # Each contiguous triple covers all three spans. Shuffle mothers.
        for ids in torch.randperm(len(x), generator=gen).split(bs):
            h.update(ids.numpy().tobytes())
            lr = 0.00015 + 0.5 * (0.003 - 0.00015) * (
                1 + math.cos(math.pi * t / (steps - 1))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            z = layer(base[ids].flatten(0, 2)).reshape(len(ids), 2, 4, -1)
            v = loss(z, arm)
            v.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                layer.parameters(), float("inf"), error_if_nonfinite=True
            )
            opt.step()
            t += 1
            epoch_values.append([v.item(), norm.item()])
        log.append(np.mean(epoch_values, 0).tolist())
    ensure(t == steps, "budget")
    path = out / (arm + ".pt")
    torch.save(dict(weights=layer.state_dict(), avg=mu, rms=r), path)
    return restore(torch.load(path, weights_only=True)), dict(
        steps=t, order=h.hexdigest(), curve=log, sha=sha(path)
    )


def draw(q, n, kind):
    # Triples drawn *before* observing signs. Order candidates only for scoring.
    v = shape(q, n, kind).prod(-1).reshape(3, -1)
    return torch.where((v[1] * v[2] < 0), v[0] * v[1], 0.0)


def questions(gold, v, n, q):
    # Query i is represented by its four independently encoded orientations.
    # Alternatives j,k are independent untouched records. No new encoding of them.
    a, b, c = v[0][:, 0], v[1], v[2]
    d = contrast(v[0].double())
    margin = (d * (b - c).double()).sum(-1)
    noise = d.norm(dim=-1) < 1.0e-6 * v[0].double().norm(dim=-1).mean(1)
    margin = margin.masked_fill(noise, 0)
    cosine = (
        F.normalize(a, dim=-1) * (F.normalize(b, dim=-1) - F.normalize(c, dim=-1))
    ).sum(-1)
    result = {}
    for k in ("bow", "extrema"):
        sign = draw(q, n, k)
        result[k] = torch.where(sign != 0, win(sign * margin), float("nan"))
        result[k + "_cos"] = torch.where(sign != 0, win(sign * cosine), float("nan"))
    # Report unconditioned whole-history ranking separately.
    result["global"] = win(gold * cosine)
    return result


def check_price(bridge, rec, q, p):
    meta, c, _ = split(rec)
    (m, r), mat = p
    z = torch.cat([meta, project(c, p)], 1).contiguous()
    saved = torch.frombuffer(
        bytearray(z.numpy().tobytes()), dtype=torch.float32
    ).view_as(z)
    cc = Axis.restore(saved[:, 3:], mat) * r + m
    old = torch.cat([saved[:, :3], cc], 1)
    y = bridge.decode(old)
    return dict(
        relative=float(((cc - c).norm(dim=1) / c.norm(dim=1).clamp_min(1e-9)).max()),
        **score_price(y, q),
    )


def training_bank(bridge, seed):
    data = []
    for i, n in enumerate(TRAIN):
        q = parents(COUNT // 3, (seed - 1811) * 100000 + 701000 + i * 100)
        t = orbit(q.flatten(0, 1), n).reshape(len(q), 2, 4, N, 4)
        data.append(bridge.encode(t))
        print(seed, "bank", n, flush=True)
    return torch.stack(data, 1).flatten(0, 1)


def assess(bridge, seed, models, stats, out):
    arrays = {}
    for r, regime in enumerate(("walk", "shock")):
        shock = r == 1
        q = generate(4096, (seed - 1811) * 100000 + 741000 + r * 100, shock)
        rec = bridge.encode(q)
        stats["prices"][regime] = {
            "original": score_price(bridge.decode(rec[:, : 3 + CONTENT]), q)
        }
        for arm, (raw, p) in models.items():
            if p and not raw:
                stats["prices"][regime][arm] = check_price(bridge, rec, q, p)
        for i, n in enumerate(EVAL):
            seed2 = (seed - 1811) * 100000 + 771000 + r * 10000 + i * 100
            x = parents(1024, seed2 + 77, shock)
            t = orbit(x.flatten(0, 1), n).reshape(len(x), 2, 4, N, 4)
            pair = split(bridge.encode(t))
            for arm, (raw, p) in models.items():
                a, b = project(pair[2 if raw else 1], p).unbind(1)
                mg = signed_margin(a.double(), b.double())
                noise = contrast(b.double()).norm(dim=-1) < 1.0e-6 * b.double().norm(
                    dim=-1
                ).mean(1)
                mg = mg.masked_fill(noise[:, None], 0)
                arrays[f"{regime}_{n}_matched_{arm}"] = win(mg).mean(-1).numpy()
            # All queries and candidates use distinct draws. No resampling to make a pass.
            pieces = {}
            for g in range(S // 1024):
                q = generate(3072, seed2 + g, shock)
                template = orbit(q[:1024], n)
                data = split(
                    bridge.encode(torch.cat([template.flatten(0, 1), q[1024:]]))
                )
                u = q.flatten(1)
                y = torch.cat(
                    [
                        (h[:, :, None] - h[:, None, :]).sign().mean(-1)
                        for h in u.split(128)
                    ]
                )
                iq, jq, kq = F.normalize(y, dim=-1).chunk(3)
                gold = (iq * (jq - kq)).sum(-1)
                for arm, (raw, p) in models.items():
                    z = project(data[2 if raw else 1], p)
                    v = (z[:4096].view(1024, 4, -1), *z[4096:].chunk(2))
                    for k, score in questions(gold, v, n, q).items():
                        pieces.setdefault(f"{regime}_{n}_{k}_{arm}", []).append(
                            score.numpy()
                        )
            for k, values in pieces.items():
                arrays[k] = np.concatenate(values)
            print(seed, regime, n, flush=True)
    np.savez_compressed(out / "scores.npz", **arrays)


def main(seed, folder):
    release = seal()
    ensure(seed in [1811, 1812], "seed")
    torch.set_num_threads(1)
    out = ROOT / "runs" / str(seed)
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    bridge = Bridge(folder, seed)
    stats = dict(release=release, training={}, prices={})
    models = {"native": (False, None), "raw": (True, None)}
    for key in ["fixed", "ordered"]:
        models[key] = (False, restore(load(folder, seed, key)))
    _, z, raw = split(training_bank(bridge, seed))
    for arm in ["joint", "separate", "mismatch", "raw_joint"]:
        a = arm == "raw_joint"
        p, v = fit(
            raw if a else z, "joint" if a else arm, seed, out / ("raw" if a else ".")
        )
        stats["training"][arm] = v
        models[arm] = (a, p)
        print(seed, arm, v["curve"][-1], flush=True)
    ensure(len({v["order"] for v in stats["training"].values()}) == 1, "order")
    assess(bridge, seed, models, stats, out)
    stats["scores"] = sha(out / "scores.npz")
    (out / "results.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
