import unittest

import torch

from check import D, select, triplet, variable


class TestMaps(unittest.TestCase):
    def test_fold(self):
        torch.set_num_threads(2)
        for k in range(6):
            size = 4 * 2**k
            b = select(size)
            row = torch.zeros(2, D)
            row[:, :size] = torch.arange(2 * size).view(2, size)
            v = row.flatten() @ b
            self.assertTrue(torch.equal(v[: 2 * size], torch.arange(2 * size)))
            self.assertTrue(torch.equal(v @ b.T, row.flatten()))

    def test_inputs(self):
        for q in [triplet(), variable()[0]]:
            self.assertTrue((q[..., 1] >= q[..., [0, 3]].amax(-1)).all())
            self.assertTrue((q[..., 2] <= q[..., [0, 3]].amin(-1)).all())
            self.assertTrue((q > 0).all())
