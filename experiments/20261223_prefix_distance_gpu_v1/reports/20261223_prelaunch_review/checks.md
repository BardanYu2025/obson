# 可复核的算术与人工反例

这份附录只留复核过程。冻结目录中的 GPU 预算、入口和判据未变。开发数据仅用于核对源文件、支持度、网格和固定算术，神经前后向仅用人工序列和随机初值。不要用这份附录启动训练。

## 环境与证据

工作目录为项目根。复核机为 macOS arm64，Python 3.13.18、NumPy 2.3.3、PyArrow 26.0.1、PyTorch 2.8.0 CPU。以下各节可在独立 Python 进程中复算，唯末节按说明拼接。项目本机已具备旧实验中封存的只读行情缓存和本轮离线交付物。缓存只提供数据，研究逻辑来自此次发布。读包脚本单独见 [归因算术](attribution.md)。

~~~bash
export W=experiments/20261223_prefix_distance_gpu_v1
export PYTHONPATH="$PWD/$W"
export BABEL_CACHE="$PWD/experiments/20261215_event_memory_v3/runs/pre_gpu/cache"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m pytest -q "$W/tests" -p no:cacheprovider
~~~

每段都启用 Python 断言。仅在原机路径存在且缓存已核验时运行真实数据算术。代码中 5 和 3 为人工测试的比例常数，正式比例从训练集计算。

## 1. 离线包和 36 个封存文件

~~~python
import hashlib, json, tarfile
from pathlib import Path
from src.identity import ROOT, release, revision, SOURCE

p = Path("artifacts/babel-prefix-distance-v1.tar.gz")


def sha(v):
    return hashlib.sha256(v).hexdigest()


assert (
    sha(p.read_bytes())
    == "c2ee7f7c039366e92b72a2c3312c636c4343278db0309a4139d68befb533e14f"
)
with tarfile.open(p) as tf:
    members = tf.getmembers()
    assert all(f.isfile() and f.name.startswith(ROOT.name + "/") for f in members)
    files = {f.name.partition("/")[2]: tf.extractfile(f).read() for f in members}
    assert len(files) == len(members)
assert json.loads(files.pop("publication.json")) == dict(
    release=release(), commit=revision()
)
assert sha(files.pop("delivery-ticks.json")) == SOURCE["table_sha"]
assert sha(files.pop("release.json")) == release()
assert {k: sha(v) for k, v in files.items()} == json.loads(
    (ROOT / "release.json").read_text()
)["files"]
print("OK", len(members), len(files), release(), revision())
~~~

## 2. 月份合约逐分钟、交易日、地址、顺序与支持度

~~~python
import sys, gzip, json, csv, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from src.data import cache, addresses, quotes, schedule, signature, CFG
from src.identity import ROOT, digest
from src.evaluate import positions
from src.metrics import measure

base = Path("/Users/bardan/private/tqdata_2015")
source = json.loads(gzip.decompress((ROOT / "configs/sources.json.gz").read_bytes()))
bars, runs = cache(Path("artifacts"))
tr, cal, dev = addresses(bars, runs)
assert digest([tr, cal, dev]) == CFG["address_sha"]
items = defaultdict(list)
for a in source["files"]:
    items[a["contract"]].append(a)
order = defaultdict(list)
for j, rows in enumerate([tr, cal, dev]):
    for product, c, s, blk in rows:
        order[product, c].append((s, j))
files = 0
mins = 0
gaps = 0
folds = np.zeros(3, dtype=int)
nights = 0
for (pr, c), starts in sorted(order.items()):
    rows = np.array(sorted(starts))
    idx = rows[:, 0, None] + np.arange(512)
    cached = bars[idx]
    t = cached["m"].astype("i8")
    assert np.all(np.diff(t.flatten()) > 0)
    stamp = np.searchsorted(
        np.array(
            ["2022-10-01", "2023-01-01", "2025-01-01"], dtype="datetime64[m]"
        ).astype("i8"),
        t,
        side="right",
    )
    assert (stamp == rows[:, 1, None]).all()
    dates = list(
        csv.DictReader((base / "mapping" / f"{pr}.csv").open(encoding="utf-8-sig"))
    )
    days = np.array([d["date"] for d in dates], dtype="datetime64[D]").astype("i8")
    exp = np.array([d["underlying"] for d in dates])
    d, h = np.divmod(t, 1440)
    ix = np.searchsorted(days, d + (h >= 1260))
    assert (ix < len(days)).all() and (exp[ix] == exp[ix[:, 0, None]]).all()
    assert (np.diff(ix, axis=1) >= 0).all()
    nights += int((h >= 1260).sum() + (h < 150).sum())
    raw = []
    for f in items[c]:
        path = base / f["path"]
        assert hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == f["sha256"]
        if f["first"][:4] >= "2025":
            continue
        m = pq.read_table(
            path,
            columns=[
                "datetime_nano",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "open_oi",
                "close_oi",
            ],
        )
        time = m[0].to_numpy() // 60000000000 + 480
        take = (time <= t.max()) & (time >= t.min())
        raw.append(
            np.column_stack([time[take], *(m[k].to_numpy()[take] for k in range(1, 8))])
        )
        files += 1
    z = np.concatenate(raw)
    z = z[np.argsort(z[:, 0])]
    ri = np.searchsorted(z[:, 0], t)
    assert np.array_equal(z[:, 0][ri], t)
    assert np.all(np.diff(ri) == 1), c
    vals = z[:, 1:][ri]
    assert np.array_equal(vals[..., :4], cached["x"][..., :4])
    assert not np.any(
        (vals[..., 4] == 0)
        & (vals[..., 1] == vals[..., 2])
        & (vals[..., 5] == vals[..., 6])
    )
    assert np.isfinite(vals[..., :4]).all() and vals[..., :4].min() > 0
    assert (vals[..., 1] == vals[..., :4].max(-1)).all() and (
        vals[..., 2] == vals[..., :4].min(-1)
    ).all()
    mins += t.size
    gaps += int((np.diff(t, axis=1) > 1).sum())
    folds += np.bincount(rows[:, 1], minlength=3)
print(
    "files contracts minutes, non-adjacent minutes, night minutes, folds",
    files,
    len(order),
    mins,
    gaps,
    nights,
    folds,
    flush=True,
)
ticks = json.loads(Path("artifacts/prefix-v1-tick-table.json").read_text())
q, k = quotes(bars, dev, ticks)
assert digest(k.tolist()) == CFG["tick_sha"]
for length in CFG["lengths"]:
    for part in [q[:, :length], q[:, -length:]] if length < 512 else [q]:
        scores, _, hit = measure(part, part, np.full(len(q), length), k, True)
        assert hit.all()
        table = scores["turns"]
        u = np.diff(part[:, :, 3], axis=1)
        assert (u[:, :-1] * u[:, 1:] < 0).sum() == table["all"]["hit"]
        support = [
            table["all"]["true"],
            table["all"]["other"],
            table["flat"]["other"],
            table["one_tick"]["true"],
        ]
        rows, loc = positions(length, len(q))
        print(length, support, np.bincount(loc).min())
        assert min(support) >= 128 and np.bincount(loc).min() >= 12
for s in CFG["seeds"]:
    ids = schedule(len(tr), s)
    for a in ids.reshape(4, -1):
        assert np.array_equal(np.sort(a), np.arange(len(tr)))
    assert signature(ids) == CFG["schedule_sha"][str(s)]
    print(
        s, ids.shape, np.bincount(ids.flatten()).min(), np.bincount(ids.flatten()).max()
    )
print(
    "max-to-grid",
    np.abs(q / k[:, None, None] - np.rint(q / k[:, None, None])).max(),
    "half bp > half tick",
    float(np.mean(q[..., 3] * np.expm1(0.5 / 10000) > k[:, None] / 2)),
)
~~~

## 3. 开发集价位精度和离线档位表

~~~python
import sys, gzip, json, csv, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from src.data import cache, addresses, quotes, schedule, signature, CFG
from src.identity import ROOT, digest
from src.evaluate import positions
from src.metrics import measure

base = Path("/Users/bardan/private/tqdata_2015")
source = json.loads(gzip.decompress((ROOT / "configs/sources.json.gz").read_bytes()))
bars, runs = cache(Path("artifacts"))
tr, cal, dev = addresses(bars, runs)
assert digest([tr, cal, dev]) == CFG["address_sha"]
ticks = json.loads(Path("artifacts/prefix-v1-tick-table.json").read_text())
q, k = quotes(bars, dev, ticks)
assert (k > 0).all()
print("windows all tick", len(k), "tick tolerance distinctions")
for r in [0.5, 1.0]:
    print(
        r,
        int((q[..., 3] * np.expm1(0.5 / 10000) > k[:, None] * r).sum()),
        q[..., 3].size,
    )
idx = np.arange(512)
d = np.diff(q[..., 3], axis=1)
peak = d[:, :-1] * d[:, 1:] < 0
sm = np.minimum(abs(d[:, :-1]), abs(d[:, 1:]))
one = peak & (abs(sm / k[:, None] - 1) < 1e-6)
move = np.abs(np.diff(np.log(q[..., 3]), axis=1)) * 1e4
print(
    "true turns, small side under 0.5bp, one tick, among one tick",
    peak.sum(),
    (peak & (np.minimum(move[:, 1:], move[:, :-1]) < 0.5)).sum(),
    one.sum(),
    (one & (np.minimum(move[:, 1:], move[:, :-1]) < 0.5)).sum(),
)
print(
    "blocks products",
    np.unique([r[3] for r in dev], return_counts=True),
    len(set(r[0] for r in dev)),
)
print("n dev matched actual ancestor", tr[0], dev[0])
from src.data import ticks as extract_table

origin = extract_table(base / "metadata/futures_symbol_info.csv")
print(
    "len",
    len(origin),
    len(ticks),
    "not in zip",
    len(set(origin) - set(ticks)),
    "not in origin",
    list(set(ticks) - set(origin))[:10],
)
print(
    "mismatch",
    [
        (k, ticks[k], origin[k])
        for k in set(ticks) & set(origin)
        if ticks[k] != origin[k]
    ][:5],
)
for name, data in [("train", tr), ("cal", cal), ("dev", dev)]:
    missing = {r[1] for r in data if ticks.get(r[1]) != origin.get(r[1])}
    print(name, "any diff used", len(missing), list(missing)[:3])
assert np.array_equal(k, quotes(bars, dev, origin)[1])
~~~

## 4. 训练区单位和只有首开时的算术参照

~~~python
import sys, gzip, json, csv, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from src.data import cache, addresses, quotes, schedule, signature, CFG
from src.identity import ROOT, digest
from src.evaluate import positions
from src.metrics import measure

base = Path("/Users/bardan/private/tqdata_2015")
source = json.loads(gzip.decompress((ROOT / "configs/sources.json.gz").read_bytes()))
bars, runs = cache(Path("artifacts"))
tr, cal, dev = addresses(bars, runs)
assert digest([tr, cal, dev]) == CFG["address_sha"]
ticks = json.loads(Path("artifacts/prefix-v1-tick-table.json").read_text())
q, k = quotes(bars, dev, ticks)
assert (k > 0).all()
from src.data import raw

a = []
for s in range(0, len(tr), 512):
    p = raw(bars, tr[s : s + 512])
    r = np.abs(np.diff(np.log(p[..., 3]), axis=1)) * 1e4
    a.append(r[r > 0])
unit = float(np.median(np.concatenate(a)))
print("unit bp", unit)
flat = np.broadcast_to(q[:, 0, 0, None, None], q.shape)
err = 1e4 * np.abs(np.log(flat / q))
for name, sl in [
    ("all", slice(None)),
    ("old", slice(0, 64)),
    ("new", slice(-64, None)),
]:
    print(
        name,
        "flat joint hit",
        (err[:, sl].max(2) < 0.5).mean(),
        "median flat bp",
        np.median(err[:, sl]),
        "median sensitivity",
        np.median(1 / (1 + err[:, sl] / unit) ** 2),
    )
print("tick table denominator", len(q))
~~~

## 5. 复数旋转、三层显式循环、独立价格与长度梯度

~~~python
import torch, numpy as np
import torch.nn.functional as F
from src.net import Model, factors, components
from src.inference import encode, read
from src.train import start, gradients

torch.set_num_threads(3)


# Independent attention via complex multiplication. No future tensors in literal path.
def rot(x, a):
    r, i = x.chunk(2, -1)
    w = torch.complex(r, i) * torch.polar(torch.ones_like(a), a)
    return torch.cat([w.real, w.imag], -1)


def qkv(layer, b, p):
    q, k = layer.qk(b).chunk(2, -1)
    a = torch.arange(len(p))[:, None] * layer.pos + p[:, None] * layer.price
    return rot(q, a), rot(k, a), layer.value(b)


def score(q, k):
    return torch.dot(q, k) / (len(q) ** 0.5)


def attention(layer, b, p, causal):
    q, k, v = qkv(layer, b, p)
    out = []
    for i in range(len(b)):
        h = i + 1 if causal else len(b)
        w = torch.stack([score(q[i], k[j]) for j in range(h)]).softmax(0)
        y = b[i] + layer.out(sum(w[j] * v[j] for j in range(h)))
        out.append(y + layer.ff(y))
    return torch.stack(out)


def literal(net, x, a):
    e, d = net.encoder, net.decoder
    b = e.up(x)
    h = attention(e.attn, b + e.f(b), x[:, 1], True)
    q, k, v = qkv(e.path, h, x[:, 1])
    j = len(x) - 1
    zs = []
    for i in range(j + 1):
        mids = list(range(i + 1, j))
        if mids:
            # S(j,m)-S(j,i)-S(m,m)+S(m,i)
            scores = torch.stack(
                [score(q[j] - q[m], k[m] - k[i]) for m in mids]
            ).softmax(0)
            vv = sum(w * v[m] for w, m in zip(scores, mids))
        else:
            vv = torch.zeros_like(h[0])
        u = h[i] + e.path.out(vv)
        zs.append(rot(e.write(u + e.path.ff(u)), (j - i) * e.freq))
    z = F.normalize(sum(zs), dim=0) * a
    angles = [rot(F.normalize(z, dim=0), i * d.freq) for i in range(net.n)]
    r = torch.stack([d.project(v) * len(z) ** 0.5 for v in angles])
    args = torch.stack(
        [
            d.summary(torch.cat([rr, rr.new_tensor([i / net.n])]))
            for i, rr in enumerate(r)
        ]
    )
    n = int(args[:, 0].argmax()) + 1
    u = r[:n].flip(0) / (F.softplus(args[n - 1, 1]) + 0.01)
    # retain absolute token positions for the shortened candidate list: global shift cancels
    y = attention(d.attn, u, d.level(u)[:, 0], False)
    op, c, up, lo = d.out(y).flip(0).T
    result = torch.stack(
        [
            op,
            torch.maximum(op, c) + F.softplus(up),
            torch.minimum(op, c) - F.softplus(lo),
            c,
        ],
        -1,
    )
    return z, args[:, 0], result


torch.manual_seed(71245)
arch = dict(n=16, width=16, dimension=96)
m = Model(**arch).double()
q = (
    torch.randn(3, 16, 4, dtype=torch.double).sort(dim=-1).values[:, :, [1, 3, 0, 2]]
    + 1500
)
x, _, a = factors(q, 5)
x = x.double().requires_grad_()
z = m.encoder(x, a)
out = m.decoder(z.flatten(0, 1), True)
errs = [0, 0, 0]
for b in range(3):
    for n in range(1, 17):
        w, s, r = literal(m, x[b, :n], a[b])
        i = b * 16 + n - 1
        for k, (v1, v2) in enumerate(
            [(w, z[b, n - 1]), (s, out[0][i]), (r, out[2][i, : len(r)])]
        ):
            errs[k] = max(errs[k], float((v1 - v2).abs().max().detach()))
            torch.testing.assert_close(v1, v2, rtol=1e-10, atol=1e-10)
        g = torch.autograd.grad(
            z[b, n - 1].dot(torch.randn(96, dtype=torch.double)), x, retain_graph=True
        )[0]
        assert (
            torch.count_nonzero(g[b, n:]) == 0
            and torch.count_nonzero(g[[j for j in range(3) if j != b]]) == 0
            and torch.all(g[b, :n].norm(dim=-1) > 0)
        )
print("independent literal max abs", errs)
for b in [0, 1, 2]:
    for arm in ["original", "distance"]:
        params = list(m.parameters())
        costs, audit = gradients(m, q[b : b + 1], 5, 3, 0.2, True, arm)
        u = torch.cat([p.grad.flatten() for p in params])
        prices, _, _ = factors(q[b : b + 1], 5.0)
        xx = prices[0].double()
        P = L = 0.0
        for n in range(1, 17):
            w, s, hard = literal(m, xx[:n], q[b, 0, 0])
            L = L - s.log_softmax(0)[n - 1] / 16
            inv = F.normalize(w, dim=0)
            rr = torch.stack(
                [
                    m.decoder.project(rot(inv, i * m.decoder.freq)) * len(w) ** 0.5
                    for i in range(16)
                ]
            )
            length = len(hard)
            k = length - 1
            val = m.decoder.summary(torch.cat([rr[k], rr.new_tensor([k / 16])]))[1]
            y = rr.flip(0) / (F.softplus(val) + 0.01)
            op, c, up, lo = (
                m.decoder.out(
                    attention(m.decoder.attn, y, m.decoder.level(y)[:, 0], False)
                )
                .flip(0)
                .T
            )
            alt = torch.stack(
                [
                    op,
                    torch.maximum(op, c) + F.softplus(up),
                    torch.minimum(op, c) - F.softplus(lo),
                    c,
                ],
                -1,
            )
            target = factors(q[b : b + 1, :n], 5)[1].double()[0]
            for i in range(n):
                age = n - 1 - i
                hit = age < length
                y = hard if hit else alt
                err = (y[age] - target[i]).abs()
                cost = (err / (1 + err)).sum() + (0 if hit else 4)
                if i > 0:
                    seen = age + 1 < length
                    y = hard if seen else alt
                    change = abs(
                        y[age, 3] - y[age + 1, 3] - (target[i, 3] - target[i - 1, 3])
                    )
                    cost = cost + change / (1 + change) + int(not seen)
                mass = [1 / n, 1 / (16 - i)]
                if arm == "distance":
                    mass.append(1 / (16 - age))
                P = P + cost / (4 + int(i > 0)) * sum(mass) / (16 * len(mass))
        g = torch.autograd.grad(P + 0.2 * L, params, allow_unused=True)
        v = torch.cat(
            [
                (a if a is not None else torch.zeros_like(p)).flatten()
                for a, p in zip(g, params)
            ]
        )
        print(
            "relative",
            b,
            arm,
            float((u - v).norm() / u.norm()),
            "objective abs",
            np.max(np.abs(np.array(costs) - [P.item(), L.item()])),
        )
        assert (u - v).norm() / u.norm() < 2e-6
~~~

## 6. 原尺寸独立截断、未来扰动和跨窗梯度

~~~python
import numpy as np, torch, json
from src.net import Model, factors
from src.inference import encode, read
from src.trace import bytes32

torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
dev = torch.device("cpu")


def sample():
    gen = torch.Generator().manual_seed(7123)
    op = 9000 + torch.randint(-10, 11, (1, 512), generator=gen).cumsum(1).double()
    c = op + torch.randint(-7, 8, (1, 512), generator=gen)
    return torch.stack((op, torch.maximum(op, c) + 1, torch.minimum(op, c) - 2, c), 2)


p = sample()
for seed in (381, 382):
    torch.manual_seed(seed)
    m = Model().eval()
    a = dict(seed=seed)
    with torch.no_grad():
        f, _, o = factors(p, 5.0)
        rows = []
        for lo in range(0, 512, 8):
            rows.append(m.encoder(f[:, : lo + 8], o, lo))
        u = torch.cat(rows, 1)[0]
        solo = torch.cat([encode(m, p[:, :k], 5.0) for k in range(1, 513)])
        a["max_rel_l2"] = float(((u - solo).norm(dim=1) / solo.norm(dim=1)).max())
        a["lengths_changed_by_batching"] = 0
        a["max_bp_difference"] = 0.0
        a["tested_bars"] = 0
        for j in range(0, 512, 8):
            x = torch.from_numpy(bytes32(u[j : j + 8]))
            y, n = read(m, x, 5.0)
            for k in range(8):
                w, jj = read(m, solo[j + k : j + k + 1], 5.0)
                h = min(int(jj), int(n[k]))
                a["lengths_changed_by_batching"] += int(n[k] != jj.item())
                a["max_bp_difference"] = max(
                    a["max_bp_difference"],
                    float(torch.abs(1e4 * torch.log(w[0, :h] / y[k, :h])).max()),
                )
                a["tested_bars"] += 1
    a["cuts"] = []
    for at in (1, 2, 17, 95, 200, 257, 510, 511):
        end = min(512, at + 5)
        p2 = p[:, :end].clone()
        p2[:, at:] *= 1.63
        v, _, anchor = factors(torch.cat([p[:, :end], p2]), 5.0)
        v.requires_grad_()
        z = m.encoder(v, anchor, at - 1)[:, 0]
        with torch.no_grad():
            baseline = m.encoder(v[:1].contiguous(), anchor[:1], at - 1)[:, 0]
            alternate = m.encoder(v[1:].contiguous(), anchor[1:], at - 1)[:, 0]
            assert torch.equal(baseline, alternate)
        (g,) = torch.autograd.grad((z[0] * torch.sin(torch.arange(4096))).sum(), v)
        assert not g[0, at:].any() and not g[1].any() and g[0, :at].norm() > 0
        a["cuts"].append(
            [
                at,
                int((z[0] != z[1]).sum()),
                float(g[0, at:].abs().max()),
                float(g[1].abs().max()),
                float(g[0, :at].norm()),
            ]
        )
    print(json.dumps(a), flush=True)
~~~

## 7. 正式模型的长度分支及全尺寸权重

~~~python
import numpy as np, torch
from src.net import Model, allocation, factors, components
from src.train import start

for arm in ["original", "distance"]:
    i = torch.arange(512)
    w = allocation(i, i, 512, arm).double()
    age = i[:, None] - i
    print(
        arm,
        "sum,age448,496;final_row,final_share,earliest/latest; single pair",
        *[
            float(v)
            for v in (
                w.sum(),
                w[age >= 448].sum(),
                w[age >= 496].sum(),
                w[-1].sum(),
                w[-1, :64].sum() / w[-1].sum(),
                w[-1, :64].sum() / w[-1, -64:].sum(),
                w[-1, 0],
            )
        ],
    )
    for seed in (381, 382):
        m, _ = start(seed, torch.device("cpu"))
        p = (torch.randn(1, 512, 4).sort(-1).values[:, :, [1, 3, 0, 2]] + 4300).double()
        x, q, a = factors(p, 3.0)
        z = m.encoder(x, a, 511)
        output = m.decoder(z.flatten(0, 1), backup=True)
        price, length = components(output, z, q, a, 511, 512, 3.0, arm)
        params = (output[0], m.decoder.summary[-1].weight, z)
        A = torch.autograd.grad(price, params, allow_unused=True, retain_graph=True)
        B = torch.autograd.grad(length, params)
        print(
            seed,
            arm,
            [
                float(u.norm()) if u is not None else None
                for u in [A[0], A[1][0], A[1][1], A[2], B[0], B[1][0], B[2]]
            ],
        )
        assert (
            A[0] is None
            and A[1][0].norm() == 0
            and A[2].norm() > 0
            and B[0].norm() > 0
            and B[1][0].norm() > 0
        )
~~~

## 8. 末行权重集中度

~~~python
import numpy as np

n, i = np.indices((512, 512)) + 1
for j in [0, 1]:
    w = (i <= n) * (1 / n + 1 / (513 - i) + j / (512 - n + i)) / (512 * (2 + j))
    r = w[-1, :64]
    u = w[n - i >= 448]
    print(
        "row %",
        100 * w[-1].sum(),
        "first1/4/8/16/32 of 64",
        100 * r.cumsum()[[0, 3, 7, 15, 31]] / r.sum(),
        "first8 among all far",
        100 * w[(n - i >= 448) & (i <= 8)].sum() / u.sum(),
        "first 1 among all far",
        100 * w[(n - i >= 448) & (i == 1)].sum() / u.sum(),
    )
    print(
        "bands% of all loss",
        [
            round(100 * w[(n - i >= lo) & (n - i < hi)].sum(), 6)
            for lo, hi in ((0, 64), (64, 448), (448, 512))
        ],
    )
    print(
        "row middle%",
        100 * w[-1, 64:-64].sum() / w[-1].sum(),
        "all 2..64 gain mass%",
        100 * w[-1, 1:64].sum(),
        "min/max",
        w[i <= n].min(),
        w.max(),
    )
~~~

## 9. 两个种子两组中断续跑和错配拒绝

~~~python
import torch, tempfile
from pathlib import Path
from src.train import start, advance, resume, persist
from src.identity import ROOT
from src.cli import fingerprint

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
arch = dict(n=13, width=16, dimension=96)
dev = torch.device("cpu")
ids = set()
for s in (381, 382):
    batches = (
        torch.randn(21, 4, 13, 4, generator=torch.Generator().manual_seed(s + 7))
        .sort(-1)
        .values[:, :, :, [1, 3, 0, 2]]
        .double()
        + 8500
    )
    pair = []
    for arm in ("original", "distance"):
        plan = {"steps": 21, "unit": 4.0, "arm": arm}
        m, opt = start(s, dev, arch)
        pair.append(fingerprint(m))
        with tempfile.TemporaryDirectory(dir=ROOT / "runs") as d:

            def step(m, o, k):
                return advance(
                    m, o, batches[k - 1], 4.0, 4, 0.32, k, 21, k in (1, 9, 13, 21), arm
                )

            h = []
            for k in range(1, 22):
                h.append(step(m, opt, k))
                if k == 9:
                    persist(Path(d), m, opt, k, plan, s, h, arch, True)
            for other, t in [
                (plan, 763 - s),
                (dict(plan, arm=("distance" if arm == "original" else "original")), s),
            ]:
                try:
                    resume(Path(d), other, t, dev, arch)
                except ValueError:
                    pass
                else:
                    raise AssertionError("wrong checkpoint accepted")
            mm, oo, k0, hh = resume(Path(d), plan, s, dev, arch)
            for k in range(k0 + 1, 22):
                hh.append(step(mm, oo, k))
            assert h == hh
            for left, right in ((m, mm), (opt, oo)):
                torch.testing.assert_close(
                    left.state_dict(), right.state_dict(), rtol=0, atol=0
                )
            print(s, arm, "21=9+12: exact", fingerprint(m)[:12], flush=True)
    assert len(set(pair)) == 1
    ids.add(pair[0])
assert len(ids) == 2
~~~

## 10. 评分反例一和二。模拟理想干预只用于构造判定输入

~~~python
import numpy as np
from src.metrics import measure, decide, paired
from src.comparison import contrast, conclude
from src.data import weights
from src.evaluate import positions

rows = [[str(i % 24), "C", i, i // 24] for i in range(648)]
short = np.arange(648) % 24 < 2
t = np.arange(512)
c = 1000 + np.tile([0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 1.0], 64)
c = c[None, :] + np.arange(648)[:, None] * 2.0
q = np.stack((c, c + 1, c - 1, c), -1)
ticks = np.ones(len(q))
stats = weights(rows)


def evaluate(arm, loss):
    r = {"scores": {}, "interventions": {}, "arm": arm, "steps": 39681}
    for n in (16, 64, 128, 256, 512):
        for view in ["prefix", "suffix"] if n < 512 else ["prefix"]:
            w = q[:, :n] if view == "prefix" else q[:, -n:]
            y = w.copy()
            l = np.full(648, n)
            if n == 512 and arm == "original":
                y[short, 0] = np.nan
                l[short] -= 1
            if n == 512 and arm == "distance" and loss:
                y[~short, 3, 1] += 2.0
            m, v, ok = measure(w, y, l, ticks, True)
            flat = np.full_like(w, w[:, 0, 0, None, None])
            _, control, _ = measure(w, flat, np.full(648, n), ticks)
            a = paired(
                rows,
                dict(
                    model=v, norm=control, swap=control, flat=control, zero_step=control
                ),
            )
            key = f"{view}-{n}"
            r["scores"][key] = dict(model=m, paired=a)
            row, loc = positions(n, len(rows))
            good = l[row] == n
            for side in ["upper", "lower"]:
                x = np.bincount(loc, weights=good) / np.bincount(loc)
                r["interventions"][f"{key}-{side}"] = dict(
                    required=True,
                    min_count=int(np.bincount(loc).min()),
                    all_rate=float(good.mean()),
                    worst_rate=float(x.min()),
                )
    r["earliest_at_last"] = ok[:, :64].mean(1)
    r["prefix_census"] = dict(
        oldest_questions_per_window=2080,
        oldest_by_window=(2016 + ok[:, :64].sum(1)).tolist(),
    )
    r["decision"] = decide(r, dict(full=stats, tick=stats))
    return r


a = evaluate("original", False)
for loss in (False, True):
    b = evaluate("distance", loss)
    result = {
        str(seed): contrast(rows, dict(a, seed=seed), dict(b, seed=seed))
        for seed in (381, 382)
    }
    raw = result["381"]
    matched = (b["earliest_at_last"] - a["earliest_at_last"])[~short]
    print(
        "extra price error",
        loss,
        "common exact length gain",
        matched.mean(),
        "total gain",
        raw["primary"]["gain"],
        "lo",
        raw["primary"]["interval"][0],
        "triangle gain",
        raw["all_far"]["gain"],
        conclude(result),
        a["decision"]["all_views_and_wick"],
        b["decision"]["all_views_and_wick"],
    )
    print(raw["improvement_positive"])
~~~

## 11. 评分反例三。仅修复首两根的高价

~~~python
import numpy as np
from src.metrics import measure, decide, paired
from src.comparison import contrast, conclude
from src.data import weights
from src.evaluate import positions

rows = [[str(i % 24), "C", i, i // 24] for i in range(648)]
short = np.arange(648) % 24 < 2
t = np.arange(512)
c = 1000 + np.tile([0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 1.0], 64)
c = c[None, :] + np.arange(648)[:, None] * 2.0
q = np.stack((c, c + 1, c - 1, c), -1)
ticks = np.ones(len(q))
stats = weights(rows)


def evaluate(arm, loss):
    r = {"scores": {}, "interventions": {}, "arm": arm, "steps": 39681}
    for n in (16, 64, 128, 256, 512):
        for view in ["prefix", "suffix"] if n < 512 else ["prefix"]:
            w = q[:, :n] if view == "prefix" else q[:, -n:]
            y = w.copy()
            l = np.full(648, n)
            if n == 512 and arm == "original":
                y[:, :2, 1] += 2.0
            if n == 512 and arm == "distance" and loss:
                y[~short, 3, 1] += 2.0
            m, v, ok = measure(w, y, l, ticks, True)
            flat = np.full_like(w, w[:, 0, 0, None, None])
            _, control, _ = measure(w, flat, np.full(648, n), ticks)
            a = paired(
                rows,
                dict(
                    model=v, norm=control, swap=control, flat=control, zero_step=control
                ),
            )
            key = f"{view}-{n}"
            r["scores"][key] = dict(model=m, paired=a)
            row, loc = positions(n, len(rows))
            good = l[row] == n
            for side in ["upper", "lower"]:
                x = np.bincount(loc, weights=good) / np.bincount(loc)
                r["interventions"][f"{key}-{side}"] = dict(
                    required=True,
                    min_count=int(np.bincount(loc).min()),
                    all_rate=float(good.mean()),
                    worst_rate=float(x.min()),
                )
    r["earliest_at_last"] = ok[:, :64].mean(1)
    r["prefix_census"] = dict(
        oldest_questions_per_window=2080,
        oldest_by_window=(2016 + ok[:, :64].sum(1)).tolist(),
    )
    r["decision"] = decide(r, dict(full=stats, tick=stats))
    return r


a = evaluate("original", False)
for loss in (False,):
    b = evaluate("distance", loss)
    result = {
        str(seed): contrast(rows, dict(a, seed=seed), dict(b, seed=seed))
        for seed in (381, 382)
    }
    raw = result["381"]
    matched = b["earliest_at_last"] - a["earliest_at_last"]
    print(
        "extra price error",
        loss,
        "common exact length gain",
        matched.mean(),
        "total gain",
        raw["primary"]["gain"],
        "lo",
        raw["primary"]["interval"][0],
        "triangle gain",
        raw["all_far"]["gain"],
        conclude(result),
        a["decision"]["all_views_and_wick"],
        b["decision"]["all_views_and_wick"],
    )
    print(raw["improvement_positive"])
~~~

## 12. 人工包一致性检查。把归因算术的函数定义部分、上述反例一和二、下段依次放在同一个进程中执行

~~~python
from src.delivery import pack
from src.identity import ROOT, save, release, revision, stamp as fstamp
import tempfile

with tempfile.TemporaryDirectory(dir=ROOT / "runs") as tmp:
    d = Path(tmp)
    files = {}

    def add(name, v):
        f = d / name
        save(f, json.loads(json.dumps(v, default=lambda o: o.tolist())))
        files[name] = f

    add("addresses.json", dict(development=rows))
    plan = dict(
        source=dict(release=release(), commit=revision()),
        steps=39681,
        addresses=fstamp(files["addresses.json"]),
        initial={"381": "X", "382": "Y"},
    )
    add("plan.json", plan)
    add("plan-receipt.json", fstamp(d / "plan.json"))
    add("decision.json", dict(matched=result))
    for seed in [381, 382]:
        add(f"paired-{seed}.json", result[str(seed)])
        for r in [a, b]:
            arm = r["arm"]
            root = f"{arm}-seed-{seed}/"
            add(
                root + "results.json",
                dict(
                    r,
                    seed=seed,
                    identity=digest(dict(plan, arm=arm)),
                    initial=plan["initial"][str(seed)],
                ),
            )
            length = np.tile(np.arange(1, 513), (648, 1)).astype("u2")
            if arm == "original":
                length[short, -1] = 511
            f = d / (root + "all-prefixes.npz")
            counts = np.zeros((512, 512, 5), "u2")
            counts[-1, :64, 4] = 594 if arm == "original" else 648
            if arm == "distance":
                counts[-1, 3, 4] -= 594
            np.savez_compressed(f, counts=counts, lengths=length)
            files[root + "all-prefixes.npz"] = f
    dest = d / "distance-review.tar.gz"
    pack(dest, files)
    v = report(dest)
    print(v[381])
    for z in v.values():
        assert z["common_rate_delta_pp"] == -1.5625 and z["common_n"] == 594
        assert abs(z["total_pp"] - 6.90104166666666) < 1e-10
        assert abs(z["bands_pp"][1] + 4.76190476190) < 1e-9
    bad = dict(
        b,
        earliest_at_last=np.ones(648),
        seed=382,
        identity=digest(dict(plan, arm="distance")),
        initial="Y",
    )
    add("distance-seed-382/results.json", bad)
    pack(dest, files)
    try:
        report(dest)
    except AssertionError:
        print("rejected inconsistent panel")
    else:
        raise AssertionError
~~~
