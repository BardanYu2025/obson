import numpy as np
from src.scale import measures, report, tick_summary

x = np.array([[[0, 1, -2, 1], [1, 3, 0.5, 0.5], [0, 0, 0, 0]]], dtype=float)
w = measures(x)
assert w.tolist() == [[[0, 2], [2, 0], [0, 0]]]
assert report(w)["no_wicks_pass"] == 1 / 3
assert abs(report(w)["top1_square"] - 0.5) < 1e-9
q = 1e4 * np.log(np.array([[[10, 11, 9, 10]], [[10, 10, 10, 10]], [[9.9, 10, 9, 10]]]))
s = tick_summary(q, ["p", "q", "p"], dict(p=1.0))
assert (
    s["eligible"] == 1
    and s["unknown"] == 1
    and s["excluded"] == 2
    and s["one_tick_below_half"] == 0
)
print("OHLC, zero shadows, concentration and grid exclusions checked")
from src.scale import canonical

r = dict(
    exchange_id="CZCE",
    product_id="AP",
    instrument_id="CZCE.AP010",
    delivery_year="2020.0",
    delivery_month="10.0",
)
assert canonical(r) == "CZCE.AP202010"
assert canonical(dict(r, delivery_year="")) is None
assert canonical(dict(r, delivery_month="13.0")) is None
assert canonical(dict(r, product_id="ap")) is None
print("Delivery fields, invalid month, case and missing year checked")
