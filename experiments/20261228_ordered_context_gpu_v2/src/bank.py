import numpy as np
from .identity import stamp, check, read, save, atomic
from .inference import validate
from .prices import encode


def cached(folder, key, net, w, identity):
    p = folder / f"{key}.npy"
    note = p.with_suffix(".json")
    if not note.exists():
        z = encode(net, w.price)
        with atomic(p) as tmp:
            with tmp.open("wb") as f:
                np.save(f, z, allow_pickle=False)
        save(note, dict(identity=identity, **stamp(p)))
    meta = read(note)
    if identity != meta["identity"]:
        raise ValueError("cache identity")
    check(p, meta)
    z = np.load(p, allow_pickle=False)
    validate(z)
    assert len(z) == len(w) and (z[:, 0] == 512).all()
    np.testing.assert_array_equal(z[:, 1], w.price[:, 0, 0].astype(np.float32))
    return z
