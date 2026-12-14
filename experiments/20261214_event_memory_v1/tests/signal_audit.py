"""Training-partition arithmetic only. No learned encoder, GPU, or saved weights."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from src.challenges import challenge, proxy
from src.common import DESIGN
from src.data import Market
from src.events import HEAD, interval_targets
from src.geometry import shape_facts
from src.panel import labels
from src.topics import Sampler, disjoint
from src.train import steps_to_hash
from src.transfer import ba, compare, hits, nested, ridge


def experiment(m, per):
    ads = disjoint(m, "train", per)
    stamps = np.stack([m.get(a, 512)["time"][[0, -1]] for a in ads])
    c = np.stack([m.get(a, 512)["value"][-64:, :4] for a in ads])
    x = torch.tensor(np.log(c) * 1.0e4)
    f = shape_facts(x)[0].numpy()
    fields = [
        torch.cat(items, 0).numpy()
        for items in zip(*[interval_targets(z) for z in x.split(512)], strict=True)
    ]
    a, b = [
        np.concatenate(
            [
                v[:, i * w : (i + 1) * w]
                for v, w in zip(fields[:4], HEAD[:4], strict=True)
            ],
            1,
        )
        for i in (0, 1)
    ]
    z = proxy(f, fields)
    assert z.shape == (len(f), 192)
    out = dict(windows=len(x), questions={})
    for key, y in {**challenge(c), "legacy": labels(c)["acceptance"]}.items():
        ok = y >= 0
        cut = np.sort(stamps[ok, 1])[int(0.7 * ok.sum())]
        tr = ok & (stamps[:, 1] < cut)
        ev = ok & (stamps[:, 0] > cut)
        train = y[tr]
        truth = y[ev]
        classes = np.bincount(train, minlength=2)
        result = dict(
            bank=classes.tolist(), queries=np.bincount(truth, minlength=2).tolist()
        )
        if classes.min() >= 512 and len(np.unique(truth)) == 2:
            indices = nested(train)
            pred = {
                k: ridge(v[tr].astype("f8"), v[ev].astype("f8"), train, indices, 1024)
                for k, v in dict(
                    facts=f,
                    raw_events=a,
                    residual_events=b,
                    with_envelope=np.column_stack([f, fields[4]]),
                    proxy=z,
                ).items()
            }
            result["ba"] = {k: ba(hits(v, truth), truth) for k, v in pred.items()}
            result["difference"] = compare(
                pred["proxy"], pred["facts"], truth, stamps[ev, 1] // 40320
            )
        else:
            result["status"] = "insufficient_support"
        out["questions"][key] = result
    return out


if __name__ == "__main__":
    torch.set_num_threads(3)
    m = Market(Path(sys.argv[1]))
    stream = steps_to_hash(Sampler(m), DESIGN["updates"])
    assert stream == DESIGN["expected_exposure_sha256"]
    print(
        json.dumps(
            dict(
                source=m.receipt,
                training_stream=stream,
                scope="training arithmetic only, no neural network",
                periods={k: experiment(m, k) for k in (1, 5, 15)},
            ),
            indent=2,
            allow_nan=False,
        )
    )
