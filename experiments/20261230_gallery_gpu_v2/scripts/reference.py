"""Rebuild private, fixed eight-candidate replay data from the verified review directory."""

from pathlib import Path
import hashlib
import json
import sys
import io
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def stamp(x):
    return dict(sha256=hashlib.sha256(x).hexdigest(), bytes=len(x))


def main():
    folder, out = map(Path, sys.argv[1:])
    contract = json.loads((ROOT / "configs/binding.json").read_text())
    original = contract["source_8"]

    def data(path, row):
        blob = path.read_bytes()
        if stamp(blob) != row:
            raise ValueError(path)
        return np.load(io.BytesIO(blob), allow_pickle=False)

    with data(folder / "controls.npz", original["controls"]) as f:
        refs = {"price": f["price"], "ids": f["ids"]}
    for k in ("873-A", "874-A"):
        with data(folder / k / "all-scores.npz", original["scores"][k]) as f:
            np.testing.assert_array_equal(f["row"], np.arange(14110))
            refs[k] = f["sim_trained"]
            refs[k + "-init"] = f["sim_initial"]
    obj = io.BytesIO()
    np.savez_compressed(obj, **refs)
    blob = obj.getvalue()
    if stamp(blob) != contract["old8"]:
        raise ValueError("old archive bytes differ")
    with out.open("xb") as f:
        f.write(blob)


if __name__ == "__main__":
    main()
