import numpy as np
from src.prepare import BAR


class Toy:
    def __init__(self):
        self.runs = [("A", "A1", 1, "train", 0, 513)] * 16
        rng = np.random.default_rng(33)
        self.bars = np.zeros((16, 513), dtype=BAR)
        self.bars["time"] = np.arange(513)
        self.bars["time"][:, 200:] += 90
        c = 1000 + np.cumsum(rng.integers(-1, 2, (16, 513)), axis=1)
        o = np.column_stack((c[:, 0], c[:, :-1]))
        self.bars["value"][:, :, :4] = np.stack(
            (o, np.maximum(o, c) + 1, np.minimum(o, c) - 1, c), axis=-1
        )

    def get(self, p, n):
        return self.bars[p[0], :n]


class Stub:
    m = Toy()

    def draw(self, step):
        return [(i, 0) for i in range(16)], [(0, 0, 0), (3, 1, 2), (6, 2, 3)]
