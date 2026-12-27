"""Reproducible CPU checks. Fixed artificial values only; no market or model I/O."""

import json
import torch
from src.readers import fit, predict, score
from src.ladder import DESIGN


def trial(seed, n, d, signal):
    g = torch.Generator().manual_seed(seed)
    a, b, c = n, 1178, 2048

    def xy(size):
        x = torch.randn(size, d, generator=g) / d**0.5
        signed = x[:, 0].sign() * x[:, 1].sign()
        if signal:
            y = torch.stack(
                (
                    (signed < 0).float(),
                    torch.zeros(size),
                    (signed > 0).float(),
                    signed,
                    1.0 + signed,
                ),
                1,
            )
        else:
            y = torch.cat(
                (
                    torch.nn.functional.one_hot(
                        torch.randint(3, (size,), generator=g), 3
                    ),
                    torch.randn(size, 1, generator=g),
                    torch.rand(size, 1, generator=g),
                ),
                1,
            )
        return x, y

    x, y = xy(a)
    v, z = xy(b)
    u, r = xy(c)
    result = fit(x, y, v, z, 1)
    pred, _ = predict(result, u)
    info = result[-1]
    return dict(
        n=n,
        d=d,
        seed=seed,
        signal=signal,
        validation=b,
        independent=c,
        trace=info,
        independent_errors={
            m: score(p, r).mean(0).tolist()
            for m, p in dict(pred, constant=y.mean(0).expand_as(r)).items()
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            dict(
                marks=DESIGN["marks"],
                noise=trial(871, 1370, 4093, False),
                interaction=trial(872, 12000, 8, True),
            ),
            allow_nan=False,
        )
    )
