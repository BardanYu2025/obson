"""Reuse fixed D and its common starting point on synthetic data only."""

import json
from pathlib import Path
import sys
import numpy as np
import torch
from cases import parent, packet, query, stream, bank, TRAIN
from checks import ROOT, sha, seal
from study import order, saved, init, digest, mix
from order import arms, unit
from gap import notes


def open_artifacts(seed, r):
    refs = json.loads((ROOT / "configs/sealed.json").read_text())[str(seed)]

    def read(name):
        p = r / str(seed) / name
        assert sha(p) == refs["assets"][name]
        return torch.load(p, map_location="cpu", weights_only=True)

    m = init(seed)
    m.load_state_dict(read("D.pt")["weights"])
    panel = order(seed, 6144, 24)
    assert digest(panel) == refs["schedule"]
    return (
        read("standard.pt")[0],
        {"fixed": init(seed).matrices(), "D": m.matrices()},
        panel[-1],
    )


@torch.no_grad()
def run(seed, folder, r):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    out = dict(seed=seed, release=seal())
    params, models, panels = open_artifacts(seed, r)
    net = parent(seed, folder)
    for name, size, rng in [
        ("training", 6144, 934700 + seed),
        ("fresh", 4096, 974301 + seed * 10),
    ]:
        x = stream(size, rng, "walk")
        # All 32 panels of the last epoch. Expose all 1024 queries
        # and all 1024 references per training span, once per span and role.
        schedule = (
            panels.numpy()
            if name == "training"
            else np.random.default_rng(seed + 201)
            .permutation(size)[:2048]
            .reshape(32, 1, 2, 32)
            .repeat(3, axis=1)
        )
        if name == "fresh":
            x = x[torch.tensor(schedule[:, 0].reshape(-1))]
            schedule = np.arange(len(x)).reshape(32, 1, 2, 32).repeat(3, 1)
        b = bank(net, x)
        record = packet(x, b[:, :, 0])[:, 3:]
        z = {
            k: torch.cat([saved(t, params, m) for t in record.split(256)])
            .double()
            .numpy()
            for k, m in models.items()
        }
        out[name] = {}
        for col, n in enumerate(TRAIN):
            i, j = schedule[:, col].transpose(1, 0, 2)
            t = np.concatenate([i.flatten(), j.flatten()])
            assert np.unique(t).size == len(t) == 2048
            f, _ = arms(x[t].numpy().astype(float), n)
            predictions = {}
            for k, m in models.items():
                pieces = []
                for ids in i.reshape(-1, 128):
                    q = query(net, x[ids], b[ids], n, True, False, True)
                    pieces.append(mix(saved(q, params, m).double()).numpy())
                p = np.concatenate(pieces)
                w = z[k][t]
                predictions[k] = (p, w)
                v = unit(w)
                predictions[k + "_cos"] = (v, v)
            a, c = np.arange(2048).reshape(2, 32, 32)
            out[name][n] = notes(f, a, c, predictions)
            print(seed, name, n, out[name][n]["D"], flush=True)
    with (ROOT / "runs" / f"{seed}.json").open("x") as fp:
        json.dump(out, fp, indent=2, allow_nan=False)


if __name__ == "__main__":
    run(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
