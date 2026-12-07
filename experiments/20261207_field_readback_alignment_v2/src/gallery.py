"""Write one self-contained, bar-selectable comparison of the two frozen readouts."""

import json
from pathlib import Path

import numpy as np


def series(data, key, i):
    a = np.asarray(data[key][i])
    if np.issubdtype(a.dtype, np.floating):
        return np.where(np.isfinite(a), a, None).tolist()
    return a.tolist()


def write_gallery(path, data, i, seed, period):
    keys = (
        "true",
        "state",
        "diagnostic_reanchored_ohlc",
        "observed_fields",
        "retrieved_top_mean",
        "hit",
        "wrong_state_hit",
        "grid_bp",
        "wrong_state_grid_bp",
        "reader_fields_bp",
        "truth_turn",
        "retrieval_turn",
        "grid_turn",
        "reader_turn",
        "prior_drift_log_bp",
        "local_close_error_log_bp",
    )
    payload = {name: series(data, name, i) for name in keys}
    payload.update(
        times=data["time"][i].astype("datetime64[m]").astype(str).tolist(),
        seed=int(seed),
        period=int(period),
        contract=str(data["contract"][i]),
    )
    encoded = json.dumps(
        payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    template = (Path(__file__).resolve().parents[1] / "assets/window.html").read_text()
    path.write_text(
        template.replace("__WINDOW_DATA__", encoded.replace("<", "\\u003c")),
        encoding="utf-8",
    )
