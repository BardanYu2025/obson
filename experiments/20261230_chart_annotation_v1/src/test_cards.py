import numpy as np
import pytest
from cards import bank, swaps, facts, chart, render, ROOT
from review import align, valid, read_html


def pad():
    t = np.zeros((512, 5), dtype=np.int64)
    t[:, 0] = np.arange(512)
    t[:, 1:] = 100
    return t


def test_facts_last_equal():
    x = pad()
    x[0, 2] = 120
    x[-15, 2] = x[-4, 2] = 110
    y = facts(x[None, :, 1:], 16)
    assert (y["high_first"][0], y["high_last"][0], y["high_hits"][0]) == (498, 509, 2)
    assert not y["later_higher"][0] and y["low_hits"][0] == 16
    assert facts(pad()[None, :, 1:], 16)["close_frac"][0] == -1


def test_two_roundtrips():
    x = pad()
    x[2, 2] = 111
    x[19, 3] = 94
    assert swaps(x[None], np.array([1])) == {0: [2, 17, 33, 1, 0, 0]}
    x[2:, 0] += 90
    assert not swaps(x[None], np.array([1]))


def test_orientation():
    a = dict(choice="B", bars=[449, 508], note="pass")
    assert align("abc", "acb", a)["choice"] == "C"
    assert align("abc", "acb", dict(a, choice="tie"))["choice"] == "tie"
    with pytest.raises(ValueError):
        align("abc", "acd", a)
    with pytest.raises(ValueError):
        valid([dict(a, bars=[1, 24])] * 12, "tail")
    assert valid([a] * 12, "tail")


def test_local_page(tmp_path):
    p = tmp_path / "index.html"
    d = {"sample": "</script>", "price": chart(pad()[:, 1:])}
    render((ROOT / "src/desk.html").read_text(), p, d)
    assert read_html(p) == d
    assert "<script src=" not in p.read_text() and "fetch(" not in p.read_text()
    with pytest.raises(FileExistsError):
        render("@@DATA@@", p, d)


def test_pack():
    rng = np.random.default_rng(2)
    rows = []
    for p in [1, 5, 15]:
        for i in range(1100):
            rows.append(
                dict(
                    id=str(len(rows)),
                    product=str(i % 17),
                    start_row=len(rows) * 512,
                    minutes=p,
                    first=i * 28800,
                    last=i * 28800 + 9000,
                    displacement=rng.random(),
                    phase="early",
                )
            )
    data = rng.integers(100, 150, (len(rows) * 512, 5), dtype=np.int32)
    pool, priority, order = bank(data, rows)
    assert [sum(r["minutes"] == p for r in pool) for p in [1, 5, 15]] == [
        1000,
        650,
        350,
    ]
    assert set(sum(order["full"], [])) == set(sum(order["tail"], []))
    assert len(priority) == 240
    assert all(
        [sum(rows[int(t)]["minutes"] == p for t in priority) == 80 for p in [1, 5, 15]]
    )
