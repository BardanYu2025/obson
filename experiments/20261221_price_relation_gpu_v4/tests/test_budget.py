"""Test admission and subsequent receipt verification using a mocked clock only."""
from types import SimpleNamespace
import numpy as np
import pytest
from src import cli
from src.identity import CFG, read


@pytest.mark.parametrize("seconds", [127.6 * 60, 9000, 9001])
def test_guarded_total(tmp_path, monkeypatch, seconds):
    assert CFG["wall_estimate_max"] == 150 * 60
    # A constant elapsed preflight of 600s, 600s for the repeated startup,
    # 300s reserve, 135% of the sum of all remaining components.
    w = CFG["weights"]
    cal = {"decision": {"weights": w}}
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: 600.0))
    monkeypatch.setattr(cli, "calibrate", lambda *args: cal)
    monkeypatch.setattr(cli, "validate", lambda *args: w)
    monkeypatch.setattr(cli, "report", lambda *args: None)
    pilot = dict(
        wall_p90=(seconds - 1500.0) / 1.35 / 8192,
        watch=0.0, encode=0.0, baseline=0.0, wick=0.0, exports=0.0,
        loss_weights=w,
    )
    monkeypatch.setattr(cli, "pilot", lambda *args: pilot)
    fake = SimpleNamespace(p=[])
    ev = {"wick": {}}
    seq = {s: np.array([s]) for s in CFG["seeds"]}
    addr = {f"plan-{s}": x for s, x in seq.items()}
    args = (tmp_path, {}, None, (None, fake, fake, seq, ev), addr, 0)
    if seconds > 9000:
        with pytest.raises(RuntimeError, match="150-minute"):
            cli.preflight(*args)
        assert not (tmp_path / "plan-receipt.json").exists()
        assert not (tmp_path / "plan.json").exists()
        # Admission cannot be bypassed with a correctly hashed over-budget plan.
        cli.write_plan(tmp_path, {}, ev, addr, read(tmp_path / "estimate.json"), calibration=cal)
        with pytest.raises(ValueError, match="over budget"):
            cli.verify(tmp_path, {}, ev, addr)
    else:
        cli.preflight(*args)
        assert (tmp_path / "plan-receipt.json").is_file()
        cli.verify(tmp_path, {}, ev, addr)
    assert read(tmp_path / "estimate.json")["estimated_seconds"] == pytest.approx(seconds)
