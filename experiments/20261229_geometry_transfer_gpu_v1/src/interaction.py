"""Sign-free cross-period consistency. Never used as a natural scoring direction."""

import numpy as np
import torch
from .identity import CFG
from .inference import encode_batch, batch
from .geometry import unit


def axes(s, t, sp, tp):
    """Each input is ordered switch, matched null. Same product excluded."""

    def kernel(a, b):
        u, w = a.chunk(2)
        v, z = b.chunk(2)
        return torch.stack(
            [(x @ y.T).double().square() for x, y in ((u, v), (u, z), (w, v), (w, z))],
            -1,
        )

    # Chunk the later period, retaining the same early set for every contrast.
    s = s.double()
    out = []
    for a, b in zip(t.chunk(2)[0].split(8), t.chunk(2)[1].split(8), strict=True):
        out.append(kernel(s, torch.cat([a, b]).double()).cpu().numpy())
    gram = np.concatenate(out, axis=1)
    keep = sp[:, None] != tp[None, :]
    if gram.shape != (len(sp), len(tp), 4) or not keep.any(0).all():
        raise ValueError("insufficient independent intervention products")
    four = (gram * keep[:, :, None]).sum(0) / keep.sum(0)[:, None]
    assert np.isfinite(four).all()
    return np.column_stack((four, four @ [1.0, -1.0, -1.0, 1.0], keep.sum(0)))


def unit_response(d, ok):
    length = torch.linalg.vector_norm(d.double(), dim=1, keepdim=True)
    return (
        (d.double() / length.clamp_min(1e-30))
        * torch.as_tensor(ok, device=d.device)[:, None]
    ).float()


def perspective(panel, later):
    # Exact same real candidates for the two matched interventions. Not selected by answer.
    rows = panel.rows["write"]
    p = np.asarray([r[0] for r in rows])
    address = np.asarray([r[2] for r in rows])
    rng = np.random.default_rng(CFG["seed"] + 1217 + later.span + later.side)
    pairs = []
    for key in later.product[: later.count]:
        valid = np.flatnonzero(p != key)
        pairs.append(rng.choice(address[valid], 2, replace=False))
    pairs = np.asarray(pairs)
    assert panel.tape[pairs + 511, 0].max() < panel.tape[later.idx, 0].min()
    return pairs


def margins(net, tape, pairs, records):
    """Candidate difference d fixed across corners. Query norm is not a factor."""
    q = tape[pairs.ravel()[:, None] + np.arange(512), 1:] / 1e4
    z = np.concatenate([encode_batch(net, q[a])[:, 3:] for a in batch(len(q))])
    pair = unit(z.astype("f8")).reshape(-1, 2, 4093)
    d = np.tile(pair[:, 0] - pair[:, 1], (2, 1))
    c = records[:, :, 3:].astype("f8")
    individual = np.einsum("mnd,md->mn", c, d)
    v = c[:, 1] - c[:, 0] - c[:, 3] + c[:, 2]
    effect = (v * d).sum(1)
    np.testing.assert_allclose(
        effect, individual @ [-1.0, 1.0, 1.0, -1.0], rtol=1e-7, atol=1e-8
    )
    size = np.linalg.norm(v, axis=1) * np.linalg.norm(d, axis=1)
    return np.column_stack(
        [
            individual,
            effect,
            np.divide(
                abs(effect), size, out=np.full_like(size, np.nan), where=size > 0
            ),
            np.linalg.norm(d, axis=1),
        ]
    )
