"""Paired, fixed-step probes. No feature or return enters the schedule."""

import math
import hashlib
import numpy as np
import torch
from .identity import digest, ROOT, read
from .ladder import DESIGN, SIZES
from .horizon import H

POOLS = (SIZES[0], SIZES[1], "interior", SIZES[2])
SPEC = read(ROOT / "configs/budget.json")


def coverage(starts, width):
    """Exact union of half-open storage intervals, including adjacent intervals."""
    if not len(starts) or (np.diff(starts) <= 0).any():
        raise ValueError("unsorted or empty library")
    gap = np.flatnonzero(np.diff(starts) > width)
    return np.column_stack(
        (starts[np.r_[0, gap + 1]], starts[np.r_[gap, len(starts) - 1]] + width)
    )


def interior(bank, h):
    """A denser grid on exactly the medium library's historical AND labelled support."""
    mid = bank.ids[bank.fit["medium"][h]]
    large = bank.fit["large"][h]
    full = bank.ids[large]
    spans = coverage(mid, 512)
    i = np.searchsorted(spans[:, 0], full, side="right") - 1
    keep = (i >= 0) & (full + 512 <= spans[i, 1])
    dense = full[keep]
    if not np.isin(mid, dense).all():
        raise ValueError("lost a medium origin")
    for w in (512, 512 + h):
        np.testing.assert_array_equal(coverage(mid, w), coverage(dense, w))
    return large[keep]


def support(bank):
    bank.fit["interior"] = {h: interior(bank, h) for h in H}
    out = {}
    for h in H:
        info = {}
        for k in POOLS:
            selected = bank.fit[k][h]
            starts = bank.ids[selected]
            union = coverage(starts, 512)
            info[k] = dict(
                n=len(starts),
                history=int((union[:, 1] - union[:, 0]).sum()),
                addresses=digest(starts.tolist()),
            )
        counts = [v["n"] for v in info.values()]
        if (
            counts != sorted(counts)
            or not np.isin(bank.fit["small"][h], bank.fit["medium"][h]).all()
            or (np.diff(bank.ids[bank.fit["large"][h]]) <= h).any()
        ):
            raise ValueError("non-nested support or overlapping targets")
        out[str(h)] = info
    return out


def layout(n):
    batch = DESIGN["batch"]
    epochs = DESIGN["marks"][-1]
    per = math.ceil(n / batch)
    marks = (SPEC["early"], *(per * j for j in SPEC["epochs"]))
    if (
        not 0 < marks[0] < per
        or marks[-1] != epochs * per
        or any(b <= a for a, b in zip(marks, marks[1:]))
    ):
        raise ValueError("budget landmarks")
    sizes = ([batch] * (per - 1) + [n - (per - 1) * batch]) * epochs
    return marks, sizes


def stream(n, ref, h, dev):
    """Full random passes without replacement, spliced into the reference batches.

    At a pass boundary, draw its first partial batch uniformly among rows not
    already in the batch. Shuffle the suffix independently. Never drop the tail.
    """
    marks, sizes = layout(ref)
    batch = DESIGN["batch"]
    total = sum(sizes)
    if not batch <= n <= ref:
        raise ValueError("insufficient rows for distinct batches")
    g = torch.Generator(device=dev).manual_seed(DESIGN["seed"] + h)
    order = np.empty(total, dtype=np.int64)
    # A private generator is used here so the large arm exactly reproduces the
    # original sequence of randperm calls. Reuse the stream for all sources.
    for start in range(0, total, n):
        p = torch.randperm(n, device=dev, generator=g).cpu().numpy()
        phase = start % ref
        tail = phase % batch
        if tail:
            need = min(batch - tail, ref - phase)
            prefix = order[start - tail : start]
            if np.isin(p[:need], prefix).any():
                forbid = np.zeros(n, dtype=bool)
                forbid[prefix] = True
                first = np.flatnonzero(~forbid[p])[:need]
                used = np.zeros(n, dtype=bool)
                used[first] = True
                suffix = p[~used]
                mix = torch.randperm(len(suffix), device=dev, generator=g).cpu().numpy()
                p = np.concatenate((p[first], suffix[mix]))
        piece = order[start : start + n]
        piece[:] = p[: len(piece)]
    signature = inspect(order, n, ref, h)
    return torch.from_numpy(order).to(dev), signature


def inspect(order, n, ref, h):
    marks, sizes = layout(ref)
    if len(order) != sum(sizes) or order.min() < 0 or order.max() >= n:
        raise ValueError("wrong training stream")
    # Check crossing batches as well as every complete permutation.
    for pos in range(0, len(order), n):
        a = order[pos : pos + n]
        if np.bincount(a, minlength=n).max() != 1:
            raise ValueError("repeated row in pass")
        within = (pos % ref) % DESIGN["batch"]
        if within:
            stop = pos + min(DESIGN["batch"] - within, ref - pos % ref)
            block = order[pos - within : stop]
            if len(np.unique(block)) != len(block):
                raise ValueError("duplicate in spliced batch")

    seen = np.cumsum(sizes)
    return dict(
        n=n,
        reference=ref,
        h=h,
        seed=DESIGN["seed"] + h,
        updates=len(sizes),
        step_sizes=digest(sizes),
        order=hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest(),
        marks=[
            dict(step=u, examples=int(seen[u - 1]), distinct=int(min(seen[u - 1], n)))
            for u in marks
        ],
    )


def prepare(panel, dev):
    counts = support(panel.bank)
    if counts != SPEC["expected"]:
        raise ValueError("unexpected equal-budget addresses")
    panel.schedules = {}
    stats = {}
    for k in POOLS:
        stats[k] = {}
        for h in H:
            ref = counts[str(h)]["large"]["n"]
            order, summary = stream(counts[str(h)][k]["n"], ref, h, dev)
            if k == "large":
                g = torch.Generator(device=dev).manual_seed(DESIGN["seed"] + h)
                for block in order.split(ref):
                    if not torch.equal(
                        block, torch.randperm(ref, device=dev, generator=g)
                    ):
                        raise ValueError("legacy permutation changed")
            # Persist only the digest in the signed plan. Regenerate on each run.
            panel.schedules[k, h] = (order.cpu(), summary)
            stats[k][str(h)] = summary
    return dict(addresses=counts, streams=stats)
