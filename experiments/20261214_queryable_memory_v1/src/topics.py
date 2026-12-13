"""Price arithmetic only. No networks, no final labels, no dependence on a model seed."""

import gzip
import json

import numpy as np

from .common import DESIGN, ROOT, atomic, save_json, sha

SCALES = tuple(DESIGN["scales"])
KINDS = ("opposite", "shape", "strength")


def tree(edges):
    parts = [(0, edges)]
    for i in range(3):
        a, b = parts[i]
        h = (a + b) // 2
        parts.extend(((a, h), (h, b)))
    return parts


def describe(paths):
    """Log bp paths -> seven normalized U,D,K triples + two intensities."""
    r = np.diff(paths, axis=-1)
    total = np.abs(r).sum(-1)
    r = r / np.where(total > 0, total, 1)[..., None]
    out = []
    for a, b in tree(r.shape[-1]):
        u = r[..., a:b].clip(min=0)
        d = (-r[..., a:b]).clip(min=0)
        k = (u.cumsum(-1) * d - d.cumsum(-1) * u).sum(-1)
        out.extend([u.sum(-1), d.sum(-1), k])
    out.extend(
        (np.log1p(total), np.log1p(np.linalg.norm(np.diff(paths, axis=-1), axis=-1)))
    )
    return np.stack(out, -1)


def event(raw):
    """Return -1 for excluded events, 0 for re-entry and 1 for a hold."""
    y = np.log(raw[:, -128:, :4].astype("f8")) * 1e4
    hi = y[:, :96, 1].max(1)
    lo = y[:, :96, 2].min(1)
    eps = np.maximum(1.0, 0.02 * (hi - lo))
    c = y[:, 96:112, 3]
    up = c.max(1) > hi + eps
    down = c.min(1) < lo - eps
    ret = np.where(
        up, y[:, 112:, 2].min(1) <= hi + eps, y[:, 112:, 1].max(1) >= lo - eps
    )
    last = y[:, -1, 3]
    inside = (last >= lo + eps) & (last <= hi - eps)
    hold = np.where(up, last > hi + eps, last < lo - eps)
    labels = np.where(
        (up ^ down) & ret & (hi - lo > 2 * eps) & (inside | hold), hold.astype(int), -1
    )
    return labels, up.astype(int) - down.astype(int)


def disjoint(m, split, per):
    if split not in ("train", "development"):
        raise ValueError("No holdout access")
    candidates = []
    for i in m.pools[split, per]:
        for j in range(0, m.runs[i][5] - 511, 512):
            time = m.get((i, j), 512)["time"]
            candidates.append((int(time[0]), int(time[-1]), m.runs[i][0], (i, j)))
    end = {}
    rows = []
    for s, t, key, addr in sorted(candidates):
        if s > end.get(key, -1):
            end[key] = t
            rows.append(addr)
    return rows


def events(m, split, per):
    rows = disjoint(m, split, per)
    kept = []
    for start in range(0, len(rows), 1024):
        part = rows[start : start + 1024]
        lab, direction = event(
            np.stack([m.get(a, 512)["value"][-128:, :4] for a in part])
        )
        kept.extend(
            [*addr, int(y), int(z)]
            for addr, y, z in zip(part, lab, direction)
            if y >= 0
        )
    return kept, dict(
        windows=len(rows),
        counts=np.bincount([k[2] for k in kept], minlength=2).tolist(),
    )


def standardized(y):
    span = np.diff(np.percentile(y, [25, 75], axis=0), axis=0)[0]
    return (y - y.mean(0)) / np.where(span > 1e-8, span, np.inf)


def bins(v, n):
    return np.searchsorted(np.quantile(v, np.arange(1, n) / n), v, side="right")


def mine(m, period):
    cfg = DESIGN
    rng = np.random.default_rng([cfg["match_seed"], period])
    rows = list(dict.fromkeys(m.draw("train", period, 513, cfg["pool"], rng)))
    # The price attributes used for ranking always come from view A.
    paths = np.log(np.stack([m.get(a, 512)["value"][:, 3] for a in rows])) * 1e4
    products = np.array([m.runs[i][0] for i, _ in rows])
    groups = {}
    stats = {}
    for n in SCALES:
        p = paths[:, -n:]
        y = describe(p)
        net = p[:, -1] - p[:, 0]
        span = np.ptp(p, axis=1)
        tail = np.sign(p[:, -1] - p[:, -(n // 4)])
        valid = (y[:, 0] > 0) & (y[:, 1] > 0)
        ix = np.flatnonzero(valid)
        f = standardized(y[ix, :21])
        v = standardized(y[ix, 21:])
        # Each assignment matches signed direction and broad net/range strata.
        key = bins(net[ix], 3) * 9 + bins(span[ix], 3) * 3 + tail[ix]
        prod = products[ix]
        bank = [[] for _ in KINDS]

        def pick(kind, i, j, left, right):
            loc = np.flatnonzero(left)
            if not len(loc):
                return
            a = rng.choice(loc)
            loc = np.flatnonzero(right & (prod[j] != prod[j[a]]))
            if len(loc):
                b = rng.choice(loc)
                bank[kind].append([int(ix[k]) for k in (i, j[a], j[b])])

        for i in range(min(len(ix), cfg["match_anchors"])):
            j = rng.integers(len(ix), size=cfg["match_candidates"])
            j = j[prod[j] != prod[i]]
            if len(j) < 32:
                continue
            ds = ((f[j] - f[i]) ** 2).sum(1)
            dv = ((v[j] - v[i]) ** 2).sum(1)
            qs, qv = np.quantile(np.stack((ds, dv)), np.arange(1, 20) / 20, axis=1).T
            near, far = ds <= qs[4], ds >= qs[14]
            slow, fast = dv <= qv[4], dv >= qv[14]
            if qs[4] >= qs[14] or qv[4] >= qv[14]:
                continue
            pick(0, i, j, near & fast, far & slow)
            for k, dist, q, near_mask, r in [
                (1, dv, qv, near, far),
                (2, ds, qs, slow, fast),
            ]:
                code = np.searchsorted(q[1::2], dist)
                if k == 1:
                    near_mask = near_mask & (key[j] == key[i])
                    r = r & (key[j] == key[i])
                ids = np.intersect1d(code[near_mask], code[r])
                if len(ids):
                    h = rng.choice(ids)
                    pick(k, i, j, near_mask & (code == h), r & (code == h))
        for k, triples in enumerate(bank):
            if len(triples) < cfg["matched_min"]:
                raise ValueError(f"Unsupported {period} {n} {k}: {len(triples)}")
            ind = np.asarray(triples)
            summary = {"pairs": len(triples)}
            for lab, arr in [("net", net), ("span", span), ("tail", tail)]:
                z = arr[ind]
                d = np.abs(z[:, 1:] - z[:, :1])
                summary[lab + "_nearest"] = round(
                    float((0.5 + 0.5 * np.sign(d[:, 1] - d[:, 0])).mean()), 4
                )
            name = f"{period}-{n}-{k}"
            groups[name] = triples
            stats[name] = summary
        print("Matched", period, n, [len(x) for x in bank], flush=True)
    return rows, groups, stats


def freeze(m, folder):
    if (folder / "pairs.json.gz").exists():
        raise FileExistsError("Already prepared")
    asset = {"catalog": m.receipt, "periods": {}}
    audit = {"coverage": {}, "matching": {}}
    for per in DESIGN["periods"]:
        for split in ["train", "development"]:
            _, audit["coverage"][f"{per}-{split}"] = events(m, split, per)
        rows, groups, stats = mine(m, per)
        asset["periods"][str(per)] = {"rows": rows, "groups": groups}
        audit["matching"].update(stats)
    with atomic(folder / "pairs.json.gz") as file:
        file.write_bytes(
            gzip.compress(json.dumps(asset, separators=(",", ":")).encode(), mtime=0)
        )
    audit["pairs_sha256"] = sha(folder / "pairs.json.gz")
    save_json(folder / "support.json", audit)


class Sampler:
    def __init__(self, m):
        self.m = m
        fp = ROOT / "configs/pairs.json.gz"
        a = json.loads(gzip.decompress(fp.read_bytes()))
        if (
            a["catalog"] != m.receipt
            or sha(fp)
            != json.loads((ROOT / "configs/support.json").read_text())["pairs_sha256"]
        ):
            raise ValueError("Market and matching asset mismatch")
        self.pools = a["periods"]
        for period, bank in self.pools.items():
            for i, j in bank["rows"]:
                _, _, k, split, _, length = m.runs[i]
                if split != "train" or k != int(period) or j < 0 or j + 513 > length:
                    raise ValueError("Bad training address")
            for rows in bank["groups"].values():
                if len(rows) < DESIGN["matched_min"]:
                    raise ValueError("Missing triplets")

    def draw(self, step):
        # Three complete triplets followed by seven ordinary pairs. No seed/arm dependence.
        rng = np.random.default_rng([DESIGN["split_seed"], step])
        addresses = []
        meta = []
        for i, k in enumerate(DESIGN["periods"]):
            kind = (i + step) % 3
            scale = (step // 3 + i) % 4
            b = self.pools[str(k)]
            a = b["groups"][f"{k}-{SCALES[scale]}-{kind}"]
            triplet = [tuple(b["rows"][j]) for j in a[rng.integers(len(a))]]
            if len({self.m.runs[j][0] for j, _ in triplet}) != 3:
                raise ValueError("Triplet product overlap")
            addresses.extend(triplet)
            meta.append((i * 3, kind, scale))
        for i in range(7):
            k = DESIGN["periods"][(i + step) % 3]
            addresses.extend(self.m.draw("train", k, 513, 1, rng))
        return addresses, meta
