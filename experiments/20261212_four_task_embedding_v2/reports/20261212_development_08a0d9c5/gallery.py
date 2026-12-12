"""Build optional private, offline HTML using the external development package. No network."""

import re
import json
import numpy as np
from verify import base, report, arr, retrieve, serial, corr


def build_gallery():
    data = {}
    for p in (1, 5, 15):
        a, b = [dict(arr(s, p)) for s in (42, 43)]
        _, rows = retrieve(a, b)
        ok = a["whole_block"]
        t = a["time"][ok]
        true = a["true"][ok]
        pred = [u["prediction"][ok] for u in [a, b]]
        co = np.mean([corr(np.log(true[:, :, 3]), np.log(d[:, :, 3])) for d in pred], 0)
        q = [co[r["i"]] for r in rows]

        def convert(x):
            return np.rint(1e6 * np.log(x / true[:, 0:1, 0:1])).astype(int)

        full = [convert(x) for x in [true, *pred]]
        windows = []
        for i, name in enumerate(a["contract"][ok]):
            assert re.fullmatch(r"[a-zA-Z0-9._]+", str(name))
            label = (
                str(name)
                + "   "
                + str(np.datetime64(int(t[i, -1]), "m")).replace("T", " ")
            )
            windows.append(
                dict(
                    label=label,
                    anchor=true[i, 0, 0],
                    ohlc=full[0][i],
                    **{"42": full[1][i], "43": full[2][i]},
                )
            )
        data[p] = dict(
            windows=windows, rows=rows, mid=np.argmin(abs(np.array(q) - np.median(q)))
        )
    text = (report / "viewer.html.in").read_text()
    page = text.replace(
        "REVIEW_DATA",
        json.dumps(data, default=serial, allow_nan=False, separators=(",", ":")),
    )
    destination = base / "runs" / report.name / "行情重建与检索.html"
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists() and destination.read_text() != page:
        raise ValueError("Different local gallery with this name exists")
    destination.write_text(page)
    print(destination)


if __name__ == "__main__":
    build_gallery()
