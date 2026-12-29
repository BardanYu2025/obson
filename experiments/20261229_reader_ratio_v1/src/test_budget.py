import numpy as np
import torch
from ratio import ci, ratio, stress
from probe import boards, bottleneck
from trial import label


def test_counts():
    assert [ratio(i) for i in (2048, 6144, 9901)] == [127, 380, 612]
    assert ci(np.ones(64), 1811) == [1.0, 1.0]


def test_no_dependence_on_query_panel():
    torch.set_num_threads(1)
    q = stress(19)
    y = label(q)
    x = q.flatten(1)
    a = bottleneck(x[:128], y[:128], x[128:256], 311, steps=3)
    b = bottleneck(x[:128], y[:128], x[128:512], 311, steps=3)
    for k in a:
        torch.testing.assert_close(a[k], b[k][:128])
    assert boards(y)(y)[0]["joint"] == 1.0
