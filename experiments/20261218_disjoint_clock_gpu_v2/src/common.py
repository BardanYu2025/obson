import json

from .identity import ROOT, atomic, read

MARKET = read(ROOT / "configs/market-source.json")
SPLITS = ("train", "calibration", "development", "final")
FIELDS = ("open", "high", "low", "close", "volume", "open_oi", "close_oi")


def save_json(path, obj):
    with atomic(path) as tmp:
        tmp.write_text(
            json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            + "\n"
        )
