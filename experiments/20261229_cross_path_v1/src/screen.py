"""No scoring networks. Only the two old artificial models are whitelisted."""

import torch, math, hashlib, sys, json
import numpy as np
from pathlib import Path
from torch.nn import functional as F
from checks import ROOT, seal, sha, ensure
from model import Model, CONTENT, N, relative
from artificial import walk, Axis, score_price
from geometry import TRAIN, EVAL, shape
from pairs import prompts, coordinates, facts, objective, orient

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


def draw(q, n, kind):
    # Triples drawn *before* observing signs. Order candidates only for scoring.
    v = shape(q, n, kind).prod(-1).reshape(3, -1)
    return torch.where((v[1] * v[2] < 0), v[0] * v[1], 0.0)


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


def train_bank(bridge, offset):
    q = generate(COUNT, offset)
    original = bridge.encode(q)
    xs = []
    for i, n in enumerate(TRAIN):
        ix = slice(i * 4096, (i + 1) * 4096)
        inp = q[ix]
        # Both questions share the unaltered record in position 0.
        v = torch.stack([prompts(inp, n, k)[:, 1:] for k in [False, True]], 1)
        rec = bridge.encode(v)
        base = original[ix]
        all_z = torch.cat([base[:, None, None, :].expand(-1, 2, 1, -1), rec], 2)
        targets = torch.stack([coordinates(inp, n, k) for k in [False, True]], 1)
        xs.append((all_z, targets))
    return xs


def fit(bank, arm, seed, out):
    torch.manual_seed(seed + 60000)
    layer = Axis()
    opt = torch.optim.Adam(layer.parameters(), lr=0.003, foreach=False)
    gen = torch.Generator().manual_seed(seed + 70000)
    x = [split(rec)[2 if arm == "raw_joint" else 1] for rec, _ in bank]
    mu, r = scale(torch.cat([v[:, 0, 0] for v in x]))
    x = [(v - mu) / r for v in x]
    h = hashlib.sha256()
    epochs = 24
    steps = epochs * 64
    curve = []
    step = 0
    for epoch in range(epochs):
        history = []
        perm = torch.stack([torch.randperm(4096, generator=gen) for _ in TRAIN])
        h.update(perm.numpy().tobytes())
        for ids in perm.split(64, 1):
            opt.param_groups[0]["lr"] = 0.00015 + 0.5 * (0.003 - 0.00015) * (
                1 + math.cos(math.pi * step / (steps - 1))
            )
            opt.zero_grad(set_to_none=True)
            left = []
            right = []
            goal = []
            for t, idx in enumerate(ids):
                i, j = idx.chunk(2)
                left.append(x[t][i])
                right.append(x[t][j, 0, 0])
                y = bank[t][1]
                goal.extend([facts(y[i, k], y[j, k]) for k in range(2)])
            q = torch.stack(left)
            c = torch.stack(right)
            z = layer(torch.cat([q.flatten(0, 3), c.flatten(0, 1)]))
            a = z[:-96].reshape_as(q)
            b = z[-96:].reshape_as(c)
            losses = []
            for t in range(3):
                for k in range(2):
                    query = a[t, :, k]
                    if arm == "plain":
                        # Repeat unmodified x with a deterministic sign carrier. The
                        # four-term contrast equals x, no question-dependent content.
                        query = (
                            query[:, :1]
                            * query.new_tensor([1, -1, -1, 1])[None, :, None]
                        )
                    losses.append(objective(query, b[t], goal[2 * t + k], arm))
            v = torch.stack(losses).mean()
            v.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                layer.parameters(), float("inf"), error_if_nonfinite=True
            )
            opt.step()
            history.append([v.item(), norm.item()] + [u.item() for u in losses])
            step += 1
        curve.append(np.mean(history, 0).tolist())
    ensure(step == 1536, "budget")
    path = out / (arm + ".pt")
    torch.save(dict(weights=layer.state_dict(), avg=mu, rms=r), path)
    return restore(torch.load(path, weights_only=True)), dict(
        steps=step, order=h.hexdigest(), curve=curve, sha=sha(path)
    )


def options(q, bridge, n, models):
    count = len(q) // 3
    flags = [False, True]
    prompt = torch.stack([prompts(q[:count], n, k) for k in flags], 1)
    rec = split(bridge.encode(torch.cat([prompt.flatten(0, 2), q[count:]])))
    u = q.flatten(1)
    y = torch.cat(
        [(g[:, :, None] - g[:, None, :]).sign().mean(-1) for g in u.split(128)]
    )
    i, j, l = F.normalize(y, dim=-1).chunk(3)
    gold = (i * (j - l)).sum(-1)
    row = {}
    for k, kind in enumerate(["bow", "extrema"]):
        sign = draw(q, n, kind)

        def result(m):
            return torch.where(sign != 0, win(sign * m), float("nan")).numpy()

        price = coordinates(q, n, k)
        i, j, l = price.chunk(3)
        sim = lambda v: (i * v).sum(-1).prod(-1)
        row[kind + "_formula"] = result(sim(j) - sim(l))
        # Assess agreement even when only matching total returns would suffice.
        halves = q[:, -n:].reshape(3, count, 2, n // 2, 4)
        net = (halves[:, :, :, -1, 3] - halves[:, :, :, 0, 0]).sign().prod(-1)
        row[kind + "_net"] = result(net[0] * (net[1] - net[2]))
        for arm, (raw, p) in models.items():
            z = project(rec[2 if raw else 1], p)
            a = z[: 8 * count].view(count, 2, 4, -1)
            b, c = z[8 * count :].chunk(2)
            s = a[:, k]
            cos = (
                F.normalize(s[:, 0], dim=-1)
                * (F.normalize(b, dim=-1) - F.normalize(c, dim=-1))
            ).sum(-1)
            row[kind + "_" + arm] = result(orient(s, b - c))
            row[kind + "_cos_" + arm] = result(cos)
            if arm == "joint":
                row[kind + "_wrong_question"] = result(orient(a[:, 1 - k], b - c))
            if k == 0:
                row["global_" + arm] = win(gold * cos).numpy()
    return row


def main(seed, folder):
    release = seal()
    ensure(seed in (1811, 1812), "seed")
    torch.set_num_threads(1)
    out = ROOT / "runs" / str(seed)
    out.mkdir(parents=True, exist_ok=False)
    bridge = Bridge(folder, seed)
    offset = 3300000 + 100000 * (seed - 1811)
    bank = train_bank(bridge, offset)
    print(seed, "encoded", flush=True)
    models = {"native": (False, None), "raw": (True, None)}
    stats = dict(release=release, prices={}, training={})
    for key in ["fixed", "ordered"]:
        models[key] = (False, restore(load(folder, seed, key)))
    for arm in ["joint", "plain", "mismatch", "raw_joint"]:
        p, v = fit(bank, arm, seed, out)
        stats["training"][arm] = v
        models[arm] = (arm == "raw_joint", p)
        print(seed, arm, v["curve"][-1], flush=True)
    ensure(len({v["order"] for v in stats["training"].values()}) == 1, "order")
    arrays = {}
    for r, regime in enumerate(["walk", "shock"]):
        q = generate(4096, offset + 20 + r, bool(r))
        rec = bridge.encode(q)
        stats["prices"][regime] = {
            "original": score_price(bridge.decode(rec[:, : 3 + CONTENT]), q)
        }
        for arm, (raw, p) in models.items():
            if p is not None and not raw:
                stats["prices"][regime][arm] = check_price(bridge, rec, q, p)
        for i, n in enumerate(EVAL):
            scores = {}
            for g in range(S // 512):
                q = generate(1536, offset + r * 1000 + 100 + i * 100 + g, bool(r))
                for k, a in options(q, bridge, n, models).items():
                    scores.setdefault(f"{regime}_{n}_{k}", []).append(a)
            for k, v in scores.items():
                arrays[k] = np.concatenate(v)
            print(seed, regime, n, flush=True)
    np.savez_compressed(out / "scores.npz", **arrays)
    stats["scores"] = sha(out / "scores.npz")
    (out / "results.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
