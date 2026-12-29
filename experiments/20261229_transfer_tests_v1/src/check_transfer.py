"""Numpy-only evaluation of predeclared secondary questions, no model imports."""

import sys
import json
from pathlib import Path
import numpy as np
from .checks import sha, seal
from .tape import prepare, external
from .geometry import raw_scores, digest
from .criteria import build
from .evaluate import score
from .review import unpack, verify


def run(path, package=None):
    release = seal()
    p, ids, group = prepare(path, package is not None)
    kind = "dev" if package else "read"
    early = p.get("write")
    query = p.get(kind)
    raw = raw_scores(early.price, query.price, ids)
    models = {}
    if package:
        raw, models = verify(unpack(package), p, ids, group, raw)
    rows = p.rows["write"] + p.rows[kind]
    off = np.array([t[2] for t in rows])
    time = p.tape[off[:, None] + np.arange(512), 0]
    v, o, ok, contracts = external(p, rows)
    log = np.log(np.concatenate([early.price, query.price])) * 1e4
    market = build(log, time, ids, v, o, ok)
    out = score(raw, market, query.product, group, models)
    return dict(
        release=release,
        phase=kind,
        review=sha(package) if package else None,
        neural_execution=False,
        n=len(query),
        m=len(early),
        contracts=contracts,
        external_valid=int(ok.sum()),
        candidate_offsets=digest(off[ids]),
        answers=out,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "screen":
        result = run(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "post":
        result = run(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("screen INPUTS or post INPUTS REVIEW")
    print(json.dumps(result, indent=2, allow_nan=False))
