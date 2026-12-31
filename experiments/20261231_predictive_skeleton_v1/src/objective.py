def price(y, x):
    e = y - x
    return (e.abs().sum() + (e[..., 1:] - e[..., :1]).abs().sum()) / (
        len(y) * (7 * y.size(1) - 1)
    )
