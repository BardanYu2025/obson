import hashlib
import numpy as np


def schedule(rows, spec):
    address = np.array([r[2] for r in rows], dtype="<i8")
    if (
        len(rows) != spec["candidates"]
        or hashlib.sha256(address.tobytes()).hexdigest() != spec["candidate_sha"]
    ):
        raise ValueError("training split mismatch")
    block = np.array([r[1] for r in rows])
    rng = np.random.default_rng(177002)
    # Disjoint time blocks exclude contemporaneous negatives across instruments.
    table = []
    for _ in range(6144):
        seen = set()
        row = []
        while len(row) < 16:
            i = rng.integers(len(rows))
            if block[i] not in seen:
                seen.add(block[i])
                row.append(address[i])
        table.append(row)
    return np.array(table, dtype="<i8")
