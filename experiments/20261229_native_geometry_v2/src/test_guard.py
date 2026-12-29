from decision import protect_three


def test_all_positions():
    assert protect_three([0.99] * 3, [0.98] * 3)
    for i in range(3):
        bad = [0.99] * 3
        bad[i] = 0.979
        assert not protect_three([0.99] * 3, bad)
        bad[i] = 0.949
        assert not protect_three([0.95] * 3, bad)
