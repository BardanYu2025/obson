"""Portable quote overlay and candle detail for fixed and worst-score windows."""

from html import escape
from pathlib import Path

import numpy as np

from .common import atomic


def gallery(path, actual, predicted, products, period):
    error = (abs(predicted - actual) / actual).mean(axis=(1, 2))
    indices = [
        ("Preselected", min({1: 0, 5: 1, 15: 8}.get(period, 0), len(actual) - 1)),
        ("Largest four-price error", int(np.argmax(error))),
    ]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="675" viewBox="0 0 1040 675">',
        '<rect width="1040" height="675" fill="white"/>',
        '<g font-family="sans-serif" fill="#18232e"><text x="30" y="27">Full 512 closes and candles around lag 200. Blue: observed. Orange: reconstruction.</text>',
    ]
    for row, (name, i) in enumerate(indices):
        base = 52 + row * 305
        out.append(
            f'<text x="30" y="{base}">{name} | {escape(str(products[i]))} | {period} min | panel {i}</text>'
        )
        for zoom in (False, True):
            sel = slice(296, 328) if zoom else slice(None)
            a, b = actual[i, sel], predicted[i, sel]
            vals = (
                np.concatenate([a.ravel(), b.ravel()])
                if zoom
                else np.r_[a[:, 3], b[:, 3]]
            )
            lo, hi = vals.min(), vals.max()
            y0 = base + (158 if zoom else 22)

            def y(v):
                return y0 + 90 - 85 * (v - lo) / max(hi - lo, 1e-12)

            out.append(
                f'<text x="8" y="{y0 + 10}" font-size="11">{hi:.5g}</text><text x="8" y="{y0 + 90}" font-size="11">{lo:.5g}</text>'
            )
            for side, (arr, color) in enumerate(((a, "#1669aa"), (b, "#d66016"))):
                xs = np.linspace(75, 1000, len(arr))
                if not zoom:
                    points = " ".join(
                        f"{x:.1f},{y(v):.1f}" for x, v in zip(xs, arr[:, 3])
                    )
                    out.append(
                        f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.3"/>'
                    )
                    continue
                for x, (o, h, low, c) in zip(xs, arr):
                    x = x + (-4 if side == 0 else 4)
                    out.append(
                        f'<path d="M{x:.1f} {y(h):.1f}V{y(low):.1f}" stroke="{color}"/>'
                    )
                    out.append(
                        f'<rect x="{x - 2.5:.1f}" y="{min(y(o), y(c)):.1f}" width="5" height="{max(1, abs(y(o) - y(c))):.1f}" fill="{color}"/>'
                    )
    out.append("</g></svg>")
    with atomic(Path(path)) as tmp:
        tmp.write_text("\n".join(out))
