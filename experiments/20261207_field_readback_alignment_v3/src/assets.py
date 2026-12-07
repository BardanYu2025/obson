"""Read-only identity and panel checks for the parent's completed development run."""

import hashlib
import json
import numpy as np
import torch

from .common import EVALUATION, ROOT, sha
from .model import Learner
from .reader import QuoteReader, load_reader_states

PROTOCOL = json.loads((ROOT / "configs/protocol.json").read_text())
BAR = np.dtype([("time", "<i4"), ("value", "<f8", 7)])


def read_json(path):
    return json.loads(path.read_text())


def checked_hash(path, wanted):
    if sha(path) != wanted:
        raise ValueError(f"Input digest mismatch: {path}")


def digest_ints(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


class Cache:
    def __init__(self, folder):
        checked_hash(folder / "catalog.json", PROTOCOL["catalog_sha256"])
        checked_hash(folder / "bars.bin", PROTOCOL["bars_sha256"])
        self.runs = read_json(folder / "catalog.json")["runs"]
        self.bars = np.memmap(folder / "bars.bin", dtype=BAR, mode="r")

    def window(self, address, period):
        idx, offset = map(int, address)
        if not 0 <= idx < len(self.runs):
            raise ValueError("Invalid run index")
        product, contract, native, split, start, n = self.runs[idx]
        if split != "development" or native != period or not 0 <= offset <= n - 512:
            raise ValueError("Window outside the declared development period or run")
        return self.bars[start + offset : start + offset + 512], product, contract


def parent_identity(parent):
    verdict = read_json(parent / "download/development-decision.json")
    identity = verdict["identity"]
    if (
        identity["release"]
        not in (
            PROTOCOL["parent_release_sha256"],
            *PROTOCOL["compatible_parent_releases"],
        )
        or identity["catalog"] != PROTOCOL["catalog_sha256"]
        or verdict["seeds"] != PROTOCOL["seeds"]
        or verdict["steps"] != PROTOCOL["steps"]
    ):
        raise ValueError("Unexpected parent development experiment")
    return identity


def load_models(parent, identity, seed, device):
    folder = parent / f"seed-{seed}"
    pointer = read_json(folder / "latest.json")
    complete = read_json(folder / "development/complete.json")
    step = PROTOCOL["steps"]
    if (
        pointer["step"] != step
        or pointer["file"] != f"step-{step}.pt"
        or pointer["sha256"] != complete["checkpoint"]
        or complete["scope"] is not None
    ):
        raise ValueError("Development score and completed checkpoint differ")
    file = folder / pointer["file"]
    checked_hash(file, complete["checkpoint"])
    ck = torch.load(file, weights_only=True, mmap=True, map_location="cpu")
    if (
        ck["identity"] != identity
        or ck["seed"] != seed
        or ck["step"] != step
        or ck["exposure_sha256"] != PROTOCOL["exposure_sha256_at_4096"]
    ):
        raise ValueError("State, seed or training-address chain mismatch")
    model = Learner().to(device).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    reader_file = folder / "readers.pt"
    checked_hash(reader_file, complete["readers"])
    reader = QuoteReader().to(device).eval().requires_grad_(False)
    reader.load_state_dict(
        load_reader_states(reader_file, complete["checkpoint"])["state"]
    )
    return model, reader, complete


def read_panel(folder, cache, per, complete):
    name = f"prices-{per}.npz"
    checked_hash(folder / name, complete["outputs"][name])
    with np.load(folder / name, allow_pickle=False) as archive:
        values = {
            k: archive[k]
            for k in (
                "true",
                "state",
                "shuffle",
                "addresses",
                "match",
                "time",
                "product",
                "market_block",
                "whole_block",
                "matched",
            )
        }
        if float(archive["turn_deadband_log_bp"]) != EVALUATION["turn_deadband_log_bp"]:
            raise ValueError("Parent turn scale mismatch")
    spec = PROTOCOL["panels"][str(per)]
    for key, control in (
        ("addresses", "addresses_sha256"),
        ("match", "matches_sha256"),
        ("market_block", "blocks_sha256"),
        ("whole_block", "whole_block_sha256"),
    ):
        if digest_ints(values[key]) != spec[control]:
            raise ValueError(f"Development {key} differs from the prespecified panel")
    if len(values["true"]) != spec["windows"] or not np.array_equal(
        values["matched"], values["match"][:, 0] >= 0
    ):
        raise ValueError("Invalid panel or matched mask")
    raw, donors, contracts = [], [], []
    for i, address in enumerate(values["addresses"]):
        bars, product, contract = cache.window(address, per)
        if (
            product != values["product"][i]
            or not np.array_equal(bars["time"], values["time"][i])
            or not np.array_equal(bars["value"][:, :4], values["true"][i])
        ):
            raise ValueError(
                "Market time, product or actual OHLC differs from the archived panel"
            )
        contracts.append(contract)
        raw.append(bars)
        if values["matched"][i]:
            donor, dp, dc = cache.window(values["match"][i], per)
            if (
                dp != product
                or dc != contract
                or not (
                    donor["time"][-1] < bars["time"][0]
                    or donor["time"][0] > bars["time"][-1]
                )
            ):
                raise ValueError(
                    "Wrong-state donor must be nonoverlapping within the same contract"
                )
            donors.append(donor)
        else:
            donors.append(None)
    values["contract"] = np.asarray(contracts)
    return values, np.stack(raw), donors
