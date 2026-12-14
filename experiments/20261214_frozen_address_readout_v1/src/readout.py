"""Extract frozen stages, then fit only independent affine ridge probes."""

import hashlib
import torch
from .net import IntervalNet, sliding_fields, overlap_average
from torch.nn import functional as F


def fingerprint(net):
    h = hashlib.sha256()
    for name, v in net.state_dict().items():
        h.update(name.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_parent(path, meta, cfg):
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("parent sha")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (
        ck["seed"] != meta["seed"]
        or ck["arm"] != meta["arm"]
        or ck["step"] != cfg["steps"]
    ):
        raise ValueError("parent identity")
    torch.manual_seed(ck["seed"])
    net = IntervalNet()
    net.enc.configure(ck["arm"].split("_")[0])
    net.load_state_dict(ck["model"], strict=True)
    if fingerprint(net) != meta["final"]:
        raise ValueError("wrong restored tensors")
    return net.eval().requires_grad_(False)


def chunks(x):
    return x.reshape(len(x), 8, 192)


def broadcast(x):
    return x[:, None, :].expand(-1, 8, -1)


def downstream(net, z):
    # No access to OHLC, compressed coefficients, local tokens or targets.
    enc = net.enc
    u = z + 0.1 * net.route(z)
    raw = enc.decode_fields(u) * 8**0.5
    avg = overlap_average(net.expand(raw))
    q = net.read(avg.reshape(len(z), 64, 24)).reshape(len(z), 8, 192)
    return dict(routed=chunks(raw), average=chunks(avg), query=F.layer_norm(q, (192,)))


@torch.no_grad()
def features(net, x, check=False):
    e = net.enc
    h = e.inp(sliding_fields(x))
    prev = F.pad(h[:, :-8], (0, 0, 8, 0))
    h = h + 0.3 * e.local(torch.cat((prev, h), dim=2))
    local = e.squeeze["512"](h)
    v = e.encode_fields(local)
    z = e.norm(v + 0.10 * e.mix(v))
    projected = e.decode_fields(v)
    ans = dict(
        local=chunks(local),
        coeff=broadcast(v),
        state=broadcast(z),
        projected=chunks(projected),
        **downstream(net, z),
    )
    if check:
        if not torch.equal(e(x), z):
            raise ArithmeticError("different parent")
        for j in range(8):
            q = net.query(z, torch.full((len(z),), j * 64, dtype=torch.long))[0]
            if not torch.equal(q, ans["query"][:, j]):
                raise ArithmeticError("different query")
        if not torch.allclose(e.encode_fields(projected), v, rtol=3e-5, atol=2e-5):
            raise ArithmeticError("basis round trip")
    return ans


@torch.no_grad()
def extract(net, x, cfg):
    ans = {k: [] for k in cfg["sources"]}
    for i, b in enumerate(x.split(cfg["batch"])):
        out = features(net, b, check=i == 0)
        for k, v in out.items():
            ans[k].append(v.contiguous())
    return {k: torch.cat(v) for k, v in ans.items()}


def apply(head, x):
    return (x.double().transpose(0, 1) @ head["weight"]).transpose(0, 1) + head[
        "intercept"
    ]


def select(cal, dev, ycal, ydev, grid):
    # Reuse the same sufficient statistics across the grid, including the intercept.
    x = cal.double()
    mx = x.mean(0)
    my = ycal.mean(0)
    a = (x - mx).transpose(0, 1)
    gram = a.transpose(1, 2) @ a
    scale = gram.diagonal(dim1=1, dim2=2).mean(-1)
    if not (scale > 0).all():
        raise ArithmeticError("constant representation")
    rhs = a.transpose(1, 2) @ (ycal - my).transpose(0, 1)
    loss = []
    for lam in grid:
        b = torch.linalg.solve(
            gram + lam * scale[:, None, None] * torch.eye(x.size(-1), dtype=x.dtype),
            rhs,
        )
        head = dict(weight=b, intercept=my - (mx[:, None, :] @ b).squeeze(1))
        score = (apply(head, dev) - ydev).square().mean().item()
        if not torch.isfinite(b).all() or not 0 <= score < float("inf"):
            raise ArithmeticError("unstable probe")
        loss.append(score)
        if len(loss) == 1 or score < min(loss[:-1]):
            chosen = head
    return chosen, dict(loss=loss, selected=grid[loss.index(min(loss))])
