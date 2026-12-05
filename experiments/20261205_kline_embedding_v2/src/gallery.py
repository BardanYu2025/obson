"""Candle chart of two preregistered development windows, using the exported prices."""

from xml.etree.ElementTree import Element, SubElement, tostring

import numpy as np

from .common import atomic


def write_gallery(path, prices):
    addresses = (0, 255)
    series = ("truth", "dense-42", "moe-42", "dense-43", "moe-43")
    root = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1280",
        height="1000",
        viewBox="0 0 1280 1000",
    )

    def draw(kind, **attrs):
        return SubElement(
            root, kind, {k.replace("_", "-"): str(v) for k, v in attrs.items()}
        )

    def label(x, y, value, size=15):
        draw(
            "text", x=x, y=y, fill="#1b2838", font_family="sans-serif", font_size=size
        ).text = value

    draw("rect", width=1280, height=1000, fill="white")
    label(
        26, 31, "Past 64 one-minute candles | same price scale within each column", 20
    )
    label(
        26,
        58,
        "Rows are actual quotes and the four final models. Dashed lines mark a break in wall-clock time.",
    )
    for col, index in enumerate(addresses):
        left = 102 + col * 625
        width = 537
        step = width / 64
        window = [prices[name][index] for name in series]
        low = min(v[:, 2].min() for v in window)
        high = max(v[:, 1].max() for v in window)
        span = max(high - low, float(prices["tick"][index]))
        label(
            left,
            98,
            f"Panel #{index + 1} | source {prices['source'][index]} | row {prices['row'][index]}",
        )
        gaps = np.where(np.diff(prices["wall"][index]) > 1)[0]
        for row, (name, candles) in enumerate(zip(series, window)):
            top = 124 + row * 174
            height = 128

            def y(quote):
                return round(top + (high - quote) * height / span, 2)

            if col == 0:
                label(10, top + 62, name)
            for quote in (high, (high + low) / 2, low):
                draw(
                    "line",
                    x1=left,
                    y1=y(quote),
                    x2=left + width,
                    y2=y(quote),
                    stroke="#dce1e6",
                )
                label(left, y(quote) - 3, f"{quote:.7g}", 10)
            for gap in gaps:
                x = left + (gap + 1) * step
                draw(
                    "line",
                    x1=x,
                    y1=top,
                    x2=x,
                    y2=top + height,
                    stroke="#8d969f",
                    stroke_dasharray="3 4",
                )
            for j, (o, h, l, c) in enumerate(candles):
                x = round(left + (j + 0.5) * step, 2)
                color = "#a33242" if c > o else "#16715d" if c < o else "#47596a"
                draw("line", x1=x, y1=y(h), x2=x, y2=y(l), stroke=color)
                draw(
                    "rect",
                    x=x - 2.1,
                    y=min(y(o), y(c)),
                    width=4.2,
                    height=max(abs(y(c) - y(o)), 1),
                    fill=color,
                )
    with atomic(path) as tmp:
        tmp.write_bytes(tostring(root, encoding="utf-8", xml_declaration=True))
