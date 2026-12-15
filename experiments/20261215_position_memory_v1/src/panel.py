"""Same market questions and comparisons for every method, including zero updates."""

import hashlib
import json
import numpy as np
from . import reference as ref
from .identity import SOURCE


BANDS = ("recent", "middle")
BASES = ("bar", "four", "basis", "interval", "analytic")


def digest(rows):
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def compare(found, expected):
    for key in (
        "windows",
        "query_count",
        "products",
        "items",
        "blocks",
        "classes",
        "pair_digest",
        "supported",
    ):
        if found[key] != expected[key]:
            raise ValueError(f"Wrong {key}")
    for name, fields in expected["methods"].items():
        for k, v in fields.items():
            if not np.allclose(found["methods"][name][k], v, rtol=1e-7, atol=1e-7):
                raise ValueError(f"Reference changed {name}.{k}")


def panel(runs, bars, period):
    known = SOURCE["panels"][str(period)]
    bank = ref.addresses(runs, bars, period, "train")
    queries = ref.addresses(runs, bars, period, "development")
    if (
        digest(bank) != known["bank_sha"]
        or digest(queries) != known["query_sha"]
        or len(bank) != known["bank"]
    ):
        raise ValueError("Wrong address bank")
    split = len(bank)
    values = ref.batches(bank + queries, bars)
    panels = {}
    for name, v in zip(BANDS, values, strict=True):
        b = {k: w[:split] for k, w in v.items()}
        q = {k: w[split:] for k, w in v.items()}
        info = ref.score(bank, queries, b, q)
        compare(info, known[name])
        if period == 1:
            compare(info, dict(known[name], methods={"analytic": SOURCE["analytic"][name]}))
        pairs = ref.pairs(bank, queries, b["raw"], q["raw"])
        panels[name] = (b, q, pairs, info)
    print(
        "Verified",
        period,
        "min",
        len(bank),
        "bank",
        len(queries),
        "queries, both addresses",
        flush=True,
    )
    return bank, queries, panels
