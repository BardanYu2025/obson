import numpy as np


def addresses(catalog, bars, per, part):
    if part not in ("train", "calibration", "development"):
        raise ValueError()
    days = 84 if per == 15 else 28
    rows = []
    for prod, contract, p, split, start, n in catalog:
        if split != part or p != per:
            continue
        if prod in {"lh", "IF", "sn", "SA", "OI"}:
            raise ValueError("Wrong split")
        for i in range(start, start + n - 512, 513):
            a, b = int(bars[i]["m"]), int(bars[i + 512]["m"])
            if a // (1440 * days) == b // (1440 * days):
                rows.append((a, b, prod, i))
    selected = []
    last = {}
    for a, b, prod, i in sorted(rows):
        if a <= last.get(prod, -1):
            continue
        last[prod] = b
        selected.append((prod, a // (1440 * days), i, a, b))
    if part == "train":
        ids = np.linspace(0, len(selected) - 1, min(len(selected), 2048), dtype=int)
        selected = [selected[k] for k in ids]
    return selected
