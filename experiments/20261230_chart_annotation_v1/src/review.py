"""Preserve the two distinct questions and reconcile candidate identities."""

import csv
import sys
from pathlib import Path
import numpy as np
from cards import read, save, sha, verify, check, render, ROOT, scores


def valid(x, view):
    check(isinstance(x, list) and len(x) == 12)
    for i, v in enumerate(x):
        check(
            set(v)
            == (
                {"choice", "note", "bars"}
                | ({"a", "b", "c"} if view == "full" else set())
            ),
            f"fields {i + 1}",
        )
        check(v["choice"] in ("B", "C", "tie", "skip"))
        check(
            all(isinstance(w, str) and w.strip() for k, w in v.items() if k != "bars")
        )
        a, b = v["bars"]
        check(
            type(a) is int
            and type(b) is int
            and (1 if view == "full" else 449) <= a <= b <= 512
        )
    return x


def align(x, y, r):
    check(x[0] == y[0] and set(x) == set(y) and len(set(x)) == 3)
    ans = r.copy()
    if ans["choice"] in ("B", "C") and x[1] != y[1]:
        ans["choice"] = "C" if ans["choice"] == "B" else "B"
    return ans


def pick(a, b):
    return "B" if a > b + 1e-10 else "C" if a + 1e-10 < b else "tie"


def checks(out):
    meta = read(out / "manifest.json")
    check(meta["release"] == verify())
    for f, expected in meta["files"].items():
        check(sha(out / f) == expected, f)
    order = read(out / "index.json")["order"]
    check(
        len(set(sum(order["tail"], []))) == 36
        and len(set(sum(order["full"], []))) == 36
    )
    return order


def join(out, order, entries):
    first = read(out / "tail-locked.json")
    check(sha(out / "tail-locked.json") == (out / "tail.sha256").read_text().strip())
    tail = valid(first["labels"], "tail")
    check(first["manifest"] == sha(out / "manifest.json"))
    full = valid(entries, "full")
    save(out / "full-locked.json", dict(labels=full, manifest=first["manifest"]))
    payload = read_html(out / "blind.html")
    with (out / "windows.csv").open() as f:
        windows = {row["id"]: row for row in csv.DictReader(f)}
    keyed = {x[0]: (x, r) for x, r in zip(order["tail"], tail)}
    aligned = []
    comparisons = []
    for i, (g, v) in enumerate(zip(order["full"], full)):
        x, y = keyed[g[0]]
        w = align(x, g, y)
        # Free text is written with candidate roles, remap the two literal letters as well.
        if x[1] != g[1]:
            w["note"] = w["note"].translate(str.maketrans("BC", "CB"))
        aligned.append(w)
        rows = [windows[k] for k in g]
        check(
            len(set(r["product"] for r in rows)) == 3
            and all(r["phase"] == "early" for r in rows)
        )
        check(len(set(r["minutes"] for r in rows)) == 1)
        times = sorted((int(r["first"]), int(r["last"])) for r in rows)
        check(all(b[0] - a[1] >= 7 * 1440 for a, b in zip(times, times[1:])))

        def cos(n):
            z = scores(
                np.array([payload["records"][k][-n:] for k in g], float)[:, :, 3]
            )
            return pick(*(z[1:] @ z[0]))

        def closest(key):
            a, b, c = [float(r[key]) for r in rows]
            return pick(-abs(b - a), -abs(c - a))

        comparisons.append(
            dict(
                group=i + 1,
                early_view=w["choice"],
                whole_view=v["choice"],
                cos64=cos(64),
                cos512=cos(512),
                net=closest("net_bp"),
                amplitude=closest("range_bp"),
            )
        )

    def count(k, q):
        subset = [r for r in comparisons if r[k] in ("B", "C") and r[q] in ("B", "C")]
        return [sum(r[k] == r[q] for r in subset), len(subset)]

    report = dict(
        teacher="single_assistant_visual_draft",
        independent=False,
        admitted_to_training=0,
        same_over_decisive=count("early_view", "whole_view"),
        matches={
            v: {k: count(k, v) for k in ["cos64", "cos512", "net", "amplitude"]}
            for v in ["early_view", "whole_view"]
        },
        items=comparisons,
    )
    save(out / "comparison.json", report)
    save(out / "draft.json", dict(order=order["full"], tail=aligned, full=full))
    payload.update(
        notes=dict(tail=aligned, full=full),
        order=dict(tail=order["full"], full=order["full"]),
    )
    render((ROOT / "src/desk.html").read_text(), out / "examples.html", payload)
    print(report)


def read_html(p):
    import json

    return json.loads(p.read_text().split("const D=", 1)[1].split(";\nconst $=", 1)[0])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    order = checks(out)
    if sys.argv[2] == "lock":
        p = out / "tail-locked.json"
        save(
            p,
            dict(
                labels=valid(read(Path(sys.argv[3])), "tail"),
                manifest=sha(out / "manifest.json"),
            ),
        )
        with (out / "tail.sha256").open("x") as f:
            f.write(sha(p) + "\n")
        print(sha(p))
    elif sys.argv[2] == "join":
        join(out, order, read(Path(sys.argv[3])))
    else:
        raise ValueError("lock or join required")
