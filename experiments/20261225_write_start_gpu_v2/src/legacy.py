"""Fixed time-block coverage checks."""

import numpy as np


def weights(rows):
    _, c = np.unique([r[3] for r in rows], return_counts=True)
    return dict(
        windows=len(rows),
        products=len({r[0] for r in rows}),
        blocks=len(c),
        effective=float(c.sum() ** 2 / max(1, c @ c)),
    )
