import hashlib
import numpy as np
import pytest
from src import market


def test_inputs_on_toy_calibration_and_development(tmp_path, monkeypatch):
    arr = np.zeros(8 * 513, dtype=[("m", "<i4"), ("x", "<f8", 7)])
    vals = np.random.default_rng(22).integers(200, 220, (8, 513))
    arr["x"][:, 3] = vals.ravel()
    base = dict(
        offset=np.arange(8) * 513,
        block=np.arange(8) % 2,
        y=np.zeros(8),
        other=np.zeros((8, 3)),
    )
    for key in ("first", "current", "current_zero", "price", "dedicated"):
        base[key] = np.zeros((8, 256))
    for name, part in (
        ("calibration-42.npz", "calibration1"),
        ("rows-42-1.npz", "development1"),
    ):
        if part.startswith("dev"):
            base["current_pred"] = np.ones(8)
        f = tmp_path / name
        np.savez(f, **base)
        monkeypatch.setitem(market.S["members"], name, dict(sha256=market.sha(f)))
        monkeypatch.setitem(
            market.S["addresses"],
            part,
            dict(offsets=hashlib.sha256(base["offset"].tobytes()).hexdigest()),
        )
    cal, dev = market.inputs(tmp_path, arr, 42, 1)
    assert cal[4] is None and (dev[4] == 1).all()
    assert np.array_equal(cal[0], vals * 10000)
    f.write_bytes(b"broken")
    with pytest.raises(ValueError):
        market.inputs(tmp_path, arr, 42, 1)
