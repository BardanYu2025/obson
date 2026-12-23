# 末行远端得分的复核算术

2026-12-23 在收到模型结果前写定。用已有轻包复算，只读，不加载权重。只解释第 512 个收盘向量读回最早 64 根的分数。保留全部原判定。公式、限制和反例见[复审报告](review.md)。

传入原名 distance-review.tar.gz，旁边放同名追加 .json 的回执。仅检查本次自己导出的包。使用原计划的 27 个时间块，每块 24 窗。每个种子分别核对原得分、互斥贡献和共同报对长度的样本数量。共同样本内的条件差额按共同窗口等权，不纳入相加。输出的 bands_pp 依次是第 1、2–8、9–32、33–64 根的四价联合正确率差，包含报错长度的代价。轻包无法将每个位置再与共同报对长度逐窗交叉，需要时只读取原四个全包中的 observations.npz。

下段只依赖 Python 3 和 NumPy。核对回执、内部清单、冻结提交、计划、面板、逐位置和逐窗合计。如其中一项不符则停止解释。对模拟包通过，对刻意篡改了逐窗计数且重算文件清单的包拒绝。真实运行复核时还须依项目规则核对四份完整权重、运行身份及离机回执。

~~~python
import io, json, hashlib, tarfile, sys
from pathlib import Path
import numpy as np


def stamp(blob):
    return {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}


def digest(d):
    return stamp(
        json.dumps(d, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    )["sha256"]


def explain(rows, a, b, paired):
    # 对全体窗口作加法分解，条件分数单报。单位为百分点。
    blocks = np.asarray([r[3] for r in rows])
    keys, count = np.unique(blocks, return_counts=True)
    assert len(keys) == 27 and (count == 24).all()
    assert paired["primary"]["blocks"] == keys.tolist()
    x, y = a[0], b[0]
    ok_a, ok_b = a[1], b[1]
    both = ok_a & ok_b
    first = (y - x) * both
    plus = y * (~ok_a & ok_b)
    minus = -x * (ok_a & ~ok_b)
    assert np.array_equal(first + plus + minus, y - x)
    data = np.column_stack([x, y, first, plus, minus, both])
    m = np.stack([data[blocks == k].mean(0) for k in keys])
    np.testing.assert_allclose(m[:, :2], paired["primary"]["rates"], atol=1e-12, rtol=0)
    gain = m[:, 2:5].mean(0)
    assert abs(gain.sum() - paired["primary"]["gain"]) < 1e-12
    rate = (b[2] - a[2]) / len(rows)
    assert abs(rate.mean() - gain.sum()) < 1e-12
    return dict(
        total_pp=100 * gain.sum(),
        common_contribution_pp=100 * gain[0],
        only_B_pp=100 * gain[1],
        only_A_signed_pp=100 * gain[2],
        common_n=int(both.sum()),
        common_blocks=int((m[:, 5] > 0).sum()),
        common_rate_delta_pp=100 * (y[both] - x[both]).mean() if both.any() else None,
        n_A_only=int((ok_a & ~ok_b).sum()),
        n_B_only=int((~ok_a & ok_b).sum()),
        n_neither=int((~ok_a & ~ok_b).sum()),
        bands_pp=[
            100 * rate[l:r].mean() for l, r in [(0, 1), (1, 8), (8, 32), (32, 64)]
        ],
        blocks_common_positive=int((m[:, 2] > 0).sum()),
    )


def report(path):
    if not __debug__:
        raise ValueError("需要启用 Python 断言")
    p = Path(path)
    receipt = json.loads(Path(str(p) + ".json").read_text())
    assert receipt == dict(name="distance-review.tar.gz", **stamp(p.read_bytes()))
    with tarfile.open(p, "r:gz") as t:
        entries = t.getmembers()
        assert len(set(t.getnames())) == len(entries) and all(
            f.isfile() for f in entries
        )
        files = {f.name: t.extractfile(f).read() for f in entries}
    assert json.loads(files.pop("manifest.json")) == {
        k: stamp(v) for k, v in files.items()
    }
    obj = lambda k: json.loads(files[k])
    assert stamp(files["plan.json"]) == obj("plan-receipt.json")
    plan = obj("plan.json")
    assert (
        plan["source"]["release"]
        == "03b52ddb7c68b31a1b3053c68df15bd8fc0f3d429499a5c66efd4ea2bafade48"
    )
    assert plan["source"]["commit"] == "fd0a9ccd96cb9c398484000c30f9773b6cb292c5"
    assert (
        plan["steps"] == 39681 and stamp(files["addresses.json"]) == plan["addresses"]
    )
    rows = obj("addresses.json")["development"]
    assert len(rows) == 648 and len({r[2] for r in rows}) == 648
    results = {}
    for seed in (381, 382):
        parts = []
        for arm in ("original", "distance"):
            root = f"{arm}-seed-{seed}/"
            res = obj(root + "results.json")
            assert (res["arm"], res["seed"], res["steps"]) == (arm, seed, 39681)
            assert (
                res["identity"] == digest(dict(plan, arm=arm))
                and res["initial"] == plan["initial"][str(seed)]
            )
            s = np.asarray(res["earliest_at_last"], float)
            with np.load(
                io.BytesIO(files[root + "all-prefixes.npz"]), allow_pickle=False
            ) as z:
                lengths, tab = z["lengths"], z["counts"]
            assert (
                s.shape == (648,)
                and ((0 <= s) & (s <= 1)).all()
                and ((s * 64) % 1 == 0).all()
            )
            assert lengths.shape == (648, 512) and tab.shape == (512, 512, 5)
            right = lengths[:, -1] == 512
            hits = tab[-1, :64, 4].astype(float)
            assert (
                (s[~right] == 0).all()
                and (hits <= right.sum()).all()
                and hits.sum() == s.sum() * 64
            )
            stats = res["scores"]["prefix-512"]["model"]
            assert abs(stats["length"] - right.mean()) < 1e-12
            np.testing.assert_allclose(
                hits / 648,
                stats["age_success_newest_first"][::-1][:64],
                atol=1e-12,
                rtol=0,
            )
            parts.append((s, right, hits))
        paired = obj(f"paired-{seed}.json")
        assert obj("decision.json")["matched"][str(seed)] == paired
        results[seed] = explain(rows, *parts, paired)
    return results


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1]), ensure_ascii=False, indent=2))
~~~
