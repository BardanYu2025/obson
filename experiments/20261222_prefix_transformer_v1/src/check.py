"""Engineering and constructive checks on generated paths. Never used to fit the decoder."""
import json
import torch
from net import Hierarchy, prefix, local_fields, masses, history_loss, rope
from screen import build, rng, generated, ROOT


def inverse_block(block, x, mask):
    # Mathematical inverse of encoder only. Does not call the trainable decoder.
    batch, size, dim = x.shape
    if size == 512:
        x, mask = x.reshape(-1, 8, dim), mask.reshape(-1, 8)
    n = x.size(1)
    a, b = x.chunk(2, -1)
    a = a - .1 * block.mlp(b) * mask[..., None]
    h = block.qkv(block.norm(block.in_proj(a))).reshape(len(x), n, 3, -1, 16)
    q, k, v = h.permute(2, 0, 3, 1, 4).unbind()
    valid = mask[:, None, None, :] & torch.ones(n,n, dtype=torch.bool).tril()
    logits = rope(q) @ rope(k).transpose(-1,-2) / 4
    z = logits.masked_fill(~valid, -1e4).softmax(-1) @ v
    b = b - .1 * block.out_proj(z.transpose(1, 2).reshape(len(a), n, -1)) * mask[..., None]
    return torch.cat((a, b), -1).reshape(batch, size, dim)


def undo(rotation, x):
    d = len(rotation.raw)
    return x @ rotation(torch.eye(d, dtype=x.dtype)).T


def inverse(encoder, z, t):
    x = z.reshape(-1, 1, 2048)
    for i in (2,1,0):
        b, n, d = x.shape
        x = undo(encoder.time[i], x.reshape(b, n, 8, -1).transpose(2,3))
        x = x.transpose(2,3).reshape(b, -1, d//8)
        x = inverse_block(encoder.blocks[i], x, Hierarchy.active(t, 8*n))
    return undo(encoder.fields, x)


def weights():
    w, p = masses()
    assert abs(p.sum().item() - 1.) < 1e-13
    y = torch.randn(512,512,4, dtype=torch.float64,requires_grad=True)
    t = torch.arange(1,513)
    mask = Hierarchy.active(t,512)
    assert int(mask.sum()) == 131328
    pred = local_fields(y, t)
    all_risks = []
    # Compare the actual sampled loss with a direct triangular sum, also in gradient.
    for i in range(0,512,32):
        for j in range(i, i+32):
            a = pred[j, 511-j:]
            row = a.square().sum(1) / 4 + a[:, 0].cumsum(0).square() / 512
            row = row + torch.cat((a[0:1].square().sum(1)/12, a.new_zeros(j)))
            all_risks.append((row*w[:j+1]).sum())
    exact = torch.stack(all_risks).sum()
    # Evaluate all t jointly; multiply errors by sqrt(p) since metric is quadratic.
    scaled = pred * p.sqrt()[:, None, None]
    estimate = 512 * history_loss(scaled, torch.zeros_like(y), t)
    diff = abs(float((estimate-exact).detach()))
    grad = float(torch.autograd.grad(estimate-exact, y)[0].abs().max())
    assert diff < 1e-12 and grad < 1e-12
    return dict(loss=diff, gradient=grad, min_probability=p.min().item())


@torch.no_grad()
def audit():
    e, d = build(173, 'S').double()
    t = torch.arange(1,513)
    x = generated(rng(517), 1, True).expand(512,-1,-1).double()
    y = prefix(x, t)
    perturbed = torch.where(torch.arange(512) >= t[:, None], 7., x[..., 0])
    other = x.clone()
    other[..., 0] = perturbed
    assert torch.equal(y, prefix(other, t))
    z = e(y, t)
    padded = y + (~Hierarchy.active(t,512))[...,None] * 73.
    assert torch.equal(z, e(padded, t))
    inv_err = float((inverse(e, z, t) - y).abs().max())
    # Constructive witness for this exact function family only. No training.
    for a, b in zip([e.fields, *e.time], [d.fields, *d.time]):
        b.raw.copy_(-a.raw)
    pred = d(e(y,t,0.), t,0.)
    rep_err = float((pred - y).abs().max())
    assert max(rep_err, inv_err) < 1.e-10
    decoded = d(z.half().double(), t)
    isolated = 0.
    for j in (0,1,6,7,8,62,63,64,94,99,199,255,510,511):
        one = d(z[j:j+1].half().double(), t[j:j+1])
        isolated = max(isolated, float((one-decoded[j:j+1]).abs().max()))
    assert isolated < 1e-10
    # Legal relative OHLC example lost at FP16. The origin is fixed.
    a = torch.ones(1,512,4,dtype=torch.float64)
    a[:,:,0] = .125
    a[:,0,1] = 0.
    b = a.clone()
    b[0,94,2] += .0002
    assert torch.equal(a.half(), b.half()) and not torch.equal(a,b)
    return dict(inverse_max=inv_err, witness_max=rep_err, independence_max=isolated,
                prefixes=512, ignored_padding=True, no_future=True,
                fp16_identity_collision=True, lost_wick_bp=.0008)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(717)
    data = dict(weights=weights(), state=audit())
    print(data)
    folder = ROOT / "reports" / "20261222_cpu"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'check.json').open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
