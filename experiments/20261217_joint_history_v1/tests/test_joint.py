import torch
import numpy as np
from src.targets import Tasks, profile, samples
from src.run import step, restore
from src.prove import verify_joint
from src.evaluate import wick, examples, evaluate, test_data as fake


def test_construct():
    torch.set_num_threads(2)
    assert verify_joint()["used"] == 502


def test_same_input():
    r = np.random.default_rng(168)
    x, i = wick(r)
    assert len(x) == 7 and i < 6
    assert not x[:, :, :2].any()
    for j in range(1, 7):
        assert sorted(map(tuple, x[j])) == sorted(map(tuple, x[1]))
        assert np.array_equal(x[j, :16], x[1, :16]) and np.array_equal(
            x[j, -16:], x[1, -16:]
        )
    assert profile(torch.from_numpy(x)).shape == (7, 16)


def test_stopgrad():
    torch.set_num_threads(2)
    cfg = dict(d=16, heads=2)
    x = samples(np.random.default_rng(457), 4)
    out = []
    for mode in ("base", "joint"):
        torch.manual_seed(4)
        net = Tasks(**cfg)
        opt = torch.optim.AdamW(net.parameters())
        row, audit = step(net, opt, x, mode, True)
        out.append((row, audit["nine_norms"], net.amplitude.weight.detach()))
        assert restore(net, opt, x[1], mode, cfg)["equal"]
        s = fake(10111, 32)[0]
        a, b = fake(10112, 16)
        scores = evaluate(net, "closed", (s, a, b, examples(5)), True)
        assert scores["retrieval"].shape == (4, 5)
        assert scores["newwick"].shape == (5,)
    base, joint = out
    assert base[0] == joint[0] and base[1][:-1] == joint[1][:-1]
    assert max(base[1][-1]) == 0 and min(joint[1][-1]) > 0
    assert torch.equal(base[2], joint[2])
