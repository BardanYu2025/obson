import numpy as np
from src.prepare import BAR


class Toy:
    def __init__(self):
        self.runs = [(str(i), "x", 1, "train", 0, 513) for i in range(16)]
        rng = np.random.default_rng(931)
        self.bars = np.zeros((16, 513), dtype=BAR)
        self.bars["time"] = np.arange(513)
        change = rng.integers(-3, 4, (16, 513)) * np.linspace(0.2, 1.7, 16)[:, None]
        c = 2000 + np.cumsum(change, axis=1)
        o = np.column_stack([c[:, 0], c[:, :-1]])
        o[:, 250] += 9
        self.bars["value"][:, :, :4] = np.stack(
            [
                o,
                np.maximum(o, c) + rng.random(o.shape),
                np.minimum(o, c) - rng.random(o.shape),
                c,
            ],
            -1,
        )

    def get(self, addr, n):
        return self.bars[addr[0], :n]


class Stub:
    m = Toy()

    def draw(self, step):
        return [(i, 0) for i in range(16)], [6, 5, 5]
