"""Market arithmetic and local-only charts. No model or service calls."""

from pathlib import Path
import hashlib
import csv
import sys
import io
import json
import gzip
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HELD = {"AP", "IM", "SR", "au", "eg", "jd", "nr", "sc"}
CUT, LIMIT = [
    int(np.datetime64(s, "m").astype(int)) for s in ("2021-01-01", "2022-10-01")
]
PERIODS = {1: 1000, 5: 650, 15: 350}


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, msg="invariant failed"):
    if not ok:
        raise ValueError(msg)


def save(p, x):
    with p.open("x", encoding="utf8") as f:
        json.dump(x, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def read(p):
    return json.loads(p.read_text())


def verify():
    for k, v in read(ROOT / "release.json")["files"].items():
        check(sha(ROOT / k) == v, k)
    return sha(ROOT / "release.json")


def inventory(folder):
    for k, v in read(ROOT / "configs/tape.json")["files"].items():
        p = folder / k
        check(p.stat().st_size == v["bytes"] and sha(p) == v["sha256"], k)
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    rows = []
    groups = {k: [] for k in ["write", "read", "train5", "train15"]}
    end = 0
    for prod, c, n, split, j, count in read(folder / "runs.json"):
        check(j == end and count > 0)
        end = j + count
        if split != "train" or prod in HELD or n not in PERIODS:
            continue
        for i in range(j, end - 511, 512):
            t = tape[i : i + 512, 0]
            check((np.diff(t) > 0).all() and t[-1] < LIMIT)
            a, b = map(int, t[[0, -1]])
            phase = "early" if b < CUT else ("later" if a >= CUT else "cross")
            if phase == "early":
                groups["write" if n == 1 else f"train{n}"].append((prod, c, i))
            elif phase == "later" and n == 1:
                groups["read"].append((prod, c, i))
            token = digest(["card-197", prod, c, n, i])[:16]
            rows.append(
                dict(
                    id=token,
                    product=prod,
                    contract=c,
                    minutes=n,
                    start_row=i,
                    first=a,
                    last=b,
                    phase=phase,
                )
            )
    check(end == len(tape) and len({r["id"] for r in rows}) == len(rows))
    check(np.diff([r["start_row"] for r in rows]).min() >= 512)
    prior = read(ROOT / "configs/windows.json")
    for k, rr in groups.items():
        check(prior[k] == dict(n=len(rr), addresses=digest(rr)), k)
    check(
        [sum(r["minutes"] == m for r in rows) for m in PERIODS] == [33944, 5239, 1295]
    )
    return tape, rows


def facts(x, n):
    b = x[:, -n:]
    h, lows = b[:, :, 1], b[:, :, 2]
    high, low = h.max(1), lows.min(1)
    op, cl = b[:, 0, 0], b[:, -1, 3]
    w = high - low
    eh, el = h == high[:, None], lows == low[:, None]
    hf, lf = eh.argmax(1) + 513 - n, el.argmax(1) + 513 - n
    hl, ll = 512 - eh[:, ::-1].argmax(1), 512 - el[:, ::-1].argmax(1)
    up = h[:, n // 2 :].max(1) > h[:, : n // 2].max(1)
    down = lows[:, n // 2 :].min(1) < lows[:, : n // 2].min(1)
    return dict(
        n=np.full(len(x), n),
        first_open_e4=op,
        last_close_e4=cl,
        high_e4=high,
        low_e4=low,
        high_first=hf,
        high_last=hl,
        high_hits=eh.sum(1),
        low_first=lf,
        low_last=ll,
        low_hits=el.sum(1),
        net_log_bp=(np.log(cl / op) * 1e4).round(6),
        range_log_bp=(np.log(high / low) * 1e4).round(6),
        close_frac=np.divide(cl - low, w, out=np.full(len(w), -1.0), where=w > 0).round(
            6
        ),
        later_higher=up.astype(int),
        later_lower=down.astype(int),
    )


def swaps(batch, period):
    # Cut just after t, t+w and t+2w, with a continuous minute grid through t+2w+1.
    dt, o, h, lows, c = batch.transpose(2, 0, 1)
    use = o[:, 1:] == c[:, :-1]
    found = {}
    for w in (16, 32, 64):
        m = 448 - 2 * w
        ix, tt = np.nonzero(
            use[:, :m]
            & use[:, w : w + m]
            & use[:, 2 * w : 2 * w + m]
            & (c[:, :m] == c[:, w : w + m])
            & (c[:, :m] == c[:, 2 * w : 2 * w + m])
            & (
                dt[:, 2 * w + 1 : 2 * w + 1 + m] - dt[:, :m]
                == (2 * w + 1) * period[:, None]
            )
        )
        for i, t in zip(ix.tolist(), tt.tolist()):
            if i in found:
                continue
            j = t + 1
            if not np.all(np.diff(dt[i, t : j + 2 * w + 1]) == period[i]):
                continue
            pair = batch[i, j : j + 2 * w, 1:]
            a, b = np.split(pair, 2)
            if not (
                (a[:, 1].max() > b[:, 1].max() and a[:, 2].min() > b[:, 2].min())
                or (a[:, 1].max() < b[:, 1].max() and a[:, 2].min() < b[:, 2].min())
            ):
                continue
            y = batch[i, :, 1:].copy()
            y[j : j + 2 * w] = np.concatenate((b, a))
            rev = y[j : j + 2 * w]

            def high_first(z):
                return int(z[:, 1].argmax() < z[:, 2].argmin())

            def items(z):
                return sorted(map(tuple, z.tolist()))

            check(high_first(pair) != high_first(rev) and items(pair) == items(rev))
            x = batch[i, :, 1:]
            check(
                np.array_equal(x[-64:], y[-64:])
                and x[0, 0] == y[0, 0]
                and x[-1, -1] == y[-1, -1]
            )
            check(x[:, 1].max() == y[:, 1].max() and x[:, 2].min() == y[:, 2].min())
            found[i] = [
                j + 1,
                j + w,
                j + 2 * w,
                high_first(pair),
                high_first(rev),
                int(c[i, -1] > c[i, t]),
            ]
    return found


def price_files(out, tape, rows):
    counts = {}
    control = {}
    with (
        (out / "facts.csv.gz").open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf8") as stream,
        (out / "exchange.csv").open("x", newline="") as f,
    ):
        w = csv.writer(stream)
        e = csv.writer(f)
        e.writerow(
            [
                "id",
                "first",
                "middle_end",
                "last",
                "high_first",
                "high_first_if_swapped",
                "last_close_above_start",
            ]
        )
        for i in range(0, len(rows), 256):
            br = rows[i : i + 256]
            data = tape[
                np.array([r["start_row"] for r in br])[:, None] + np.arange(512)
            ]
            x = data[:, :, 1:]
            o, h, lows, c = x.transpose(2, 0, 1)
            check(
                np.all(
                    (lows > 0) & (lows <= np.minimum(o, c)) & (h >= np.maximum(o, c))
                )
            )
            for n in [16, 64, 128, 256, 512]:
                cols = facts(x, n)
                if i == 0 and n == 16:
                    w.writerow(["id", *cols])
                w.writerows(
                    zip([r["id"] for r in br], *[v.tolist() for v in cols.values()])
                )
            tests = swaps(data, np.array([r["minutes"] for r in br]))
            for j, r in enumerate(br):
                tag = r["phase"] + "_" + str(r["minutes"])
                counts[tag] = counts.get(tag, 0) + 1
                spread = int(h[j].max() - lows[j].min())
                r["net_bp"] = float(cols["net_log_bp"][j])
                r["range_bp"] = float(cols["range_log_bp"][j])
                r["displacement"] = (
                    float(abs(c[j, -1] - o[j, 0]) / spread) if spread else 0.0
                )
                if j in tests:
                    control[tag] = control.get(tag, 0) + 1
                    e.writerow([r["id"], *tests[j]])
    return counts, control


def series(tape, r):
    i = r["start_row"]
    return tape[i : i + 512, 1:]


def scores(x):
    y = x - x.mean(-1, keepdims=True)
    norms = np.linalg.norm(y, axis=-1, keepdims=True)
    return y / np.where(norms > 0, norms, 1.0)


def bank(tape, rows):
    rng = np.random.default_rng(19701)
    pool = []
    tri = []
    priority = []
    for n, total in PERIODS.items():
        subset = [r for r in rows if r["minutes"] == n and r["phase"] == "early"]
        subset.sort(key=lambda r: (r["displacement"], r["id"]))
        group = []
        source = []
        for k, q in enumerate(np.array_split(np.arange(len(subset)), 4)):
            ids = rng.permutation(q)[: total // 4 + (k < total % 4)]
            group.extend([k] * len(ids))
            source.extend(subset[t] for t in ids)
        check(len(source) == total)
        y = np.array([series(tape, r)[-64:, 3] for r in source])
        ok = np.ptp(y, axis=1) > 0
        z = scores(y.astype(float))
        used = set()

        def clear(a, b):
            left, r = source[a], source[b]
            return (
                left["product"] != r["product"]
                and max(left["first"] - r["last"], r["first"] - left["last"])
                >= 7 * 1440
            )

        for k in range(4):
            for a in np.flatnonzero(np.array(group) == k):
                if a in used or not ok[a]:
                    continue
                picks = [a]
                for j in np.argsort(-(z @ z[a]), kind="stable"):
                    if j not in used and ok[j] and all(clear(j, id0) for id0 in picks):
                        picks.append(j)
                        if len(picks) == 3:
                            break
                if len(picks) == 3:
                    used.update(picks)
                    tri.append([source[i]["id"] for i in picks])
                    break
            else:
                raise ValueError("no nonoverlapping candidates")
        priority.extend(
            [source[j]["id"] for j in rng.permutation(total) if j not in used][:80]
        )
        pool.extend(source)
    check(
        len(pool) == 2000 and len(set(priority)) == 240 and len(set(sum(tri, []))) == 36
    )
    check(not set(priority).intersection(sum(tri, [])))
    rng.shuffle(pool)
    rng.shuffle(priority)

    def draw():
        return [
            [a, b, c] if rng.integers(2) else [a, c, b]
            for a, b, c in (tri[k] for k in rng.permutation(len(tri)))
        ]

    return pool, priority, dict(tail=draw(), full=draw())


def render(template, out, payload):
    raw = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    check(template.count("@@DATA@@") == 1)
    with out.open("x", encoding="utf8") as f:
        f.write(template.replace("@@DATA@@", raw))


def chart(x):
    # Offset from the last close and GCD reduction preserve all plot ratios including for a tail alone.
    delta = x - x[-1, 3]
    return (delta // max(1, int(np.gcd.reduce(np.abs(delta).ravel())))).tolist()


def main(folder, out):
    seal = verify()
    tape, rows = inventory(folder)
    out.mkdir(parents=True, exist_ok=False)
    counts, control = price_files(out, tape, rows)
    pool, priority, order = bank(tape, rows)
    chosen = {r["id"]: r for r in pool}
    selected = set(sum(order["tail"], []))
    keys = list(dict.fromkeys(priority + list(chosen)))

    def pick(keys):
        return {k: chart(series(tape, chosen[k])) for k in keys}

    save(out / "index.json", dict(priority=priority, pool=keys, order=order))
    with (out / "windows.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    # Anonymous chart payloads remain on the local machine.
    template = (ROOT / "src/desk.html").read_text()
    render(
        template, out / "cards.html", dict(type="single", records=pick(keys), keys=keys)
    )
    render(
        template,
        out / "blind.html",
        dict(type="triple", records=pick(sorted(selected)), order=order),
    )
    save(
        out / "manifest.json",
        dict(
            release=seal,
            n=len(rows),
            facts=len(rows) * 5,
            counts=counts,
            controls=control,
            pilot=len(order["tail"]),
            pool=len(keys),
            priority=len(priority),
            files={f.name: sha(f) for f in sorted(out.iterdir())},
        ),
    )
    print((out / "manifest.json").read_text(), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
