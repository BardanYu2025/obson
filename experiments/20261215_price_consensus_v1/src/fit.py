"""Three matched readouts, one stream of frozen features per seed."""

import hashlib
import math
import torch
import numpy as np
from .reader import Consensus, objectives
from .assets import development
from .identity import CFG
from . import score


def digest(model):
    h = hashlib.sha256()
    for name, x in model.named_parameters():
        h.update(name.encode())
        h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def create(seed, device):
    models = {}
    optim = {}
    for arm in CFG["arms"]:
        torch.manual_seed(CFG["seed_offset"] + seed)
        head = Consensus(arm).to(device)
        models[arm] = head
        optim[arm] = torch.optim.AdamW(
            head.parameters(),
            lr=CFG["lr"],
            weight_decay=CFG["weight_decay"],
            foreach=False,
        )
    if len({digest(h) for h in models.values()}) != 1:
        raise ValueError("Unmatched initialization")
    return models, optim


def lr(t):
    k = CFG["warmup"]
    return (
        CFG["lr"]
        * min(t / k, 1)
        * (0.55 + 0.45 * math.cos(math.pi * max(0, t - k) / (CFG["steps"] - k)))
    )


def update(frozen, models, optim, x, step, inspect=False):
    enc, old = frozen
    with torch.no_grad():
        z = enc(x)
        base = old(z)
        y = (x - x[:, :1, :1]).float()
    if z.requires_grad or base.requires_grad:
        raise RuntimeError("Detached parent required")
    data = {}
    for name, net in models.items():
        opt = optim[name]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = lr(step)
        out = net.train()(z, base)
        loss = objectives(out, base, y)
        total = loss @ loss.new_tensor(CFG["loss_weights"])
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), CFG["clip"], error_if_nonfinite=True
        )
        if not torch.isfinite(total) or grad > CFG["norm_stop"]:
            raise FloatingPointError("Unsafe update")
        row = dict(
            terms=loss.detach().tolist(), loss=float(total.detach()), grad=float(grad)
        )
        if inspect:
            if any(p.grad is None for p in net.parameters()):
                raise ValueError("Disconnected head")
            row["vote_grad"] = float(net.vote[-1].weight.grad.norm())
            row["motion_grad"] = float(net.denoise[-1].weight.grad.norm())
            if min(row["vote_grad"], row["motion_grad"]) <= 0:
                raise ValueError("No correction gradient")
            if name == "price" and torch.count_nonzero(
                net.project[0].weight.grad[:, :256]
            ):
                raise ValueError("Price-only leak")
            if name == "locked" and torch.count_nonzero(out[-1][:, [7, 15]]):
                raise ValueError("Lock broken")
        opt.step()
        data[name] = row
    if inspect and any(
        t.grad is not None or t.requires_grad for m in frozen for t in m.parameters()
    ):
        raise RuntimeError("Parent changed")
    return dict(step=step, lr=lr(step), arms=data)


def checkpoint(models, optim, seed, identity, step, history):
    return dict(
        seed=seed,
        identity=identity,
        step=step,
        models={k: v.state_dict() for k, v in models.items()},
        optim={k: v.state_dict() for k, v in optim.items()},
        history=history,
        rng=torch.random.get_rng_state(),
        gpu_rng=torch.cuda.get_rng_state()
        if next(models["free"].parameters()).is_cuda
        else None,
    )


def restore(state, identity, device, seed):
    if (
        state["identity"] != identity
        or state["seed"] != seed
        or not 1 <= state["step"] <= CFG["steps"]
        or [e["step"] for e in state["history"]] != list(range(1, state["step"] + 1))
    ):
        raise ValueError("Checkpoint identity mismatch")
    models, opts = create(seed, device)
    for k, net in models.items():
        orig = net.inv.clone()
        net.load_state_dict(state["models"][k], strict=True)
        if not torch.equal(orig, net.inv):
            raise ValueError("Changed linear constraint")
        opts[k].load_state_dict(state["optim"][k])
        if len(opts[k].state) != sum(1 for _ in net.parameters()) or any(
            int(v["step"]) != state["step"] for v in opts[k].state.values()
        ):
            raise ValueError("Wrong optimizer step")
    torch.random.set_rng_state(state["rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["gpu_rng"], device)
    return models, opts


@torch.no_grad()
def witness(frozen, heads, x):
    z = frozen[0](x)
    base = frozen[1](z)
    return [
        a.cpu() for a in [z, base, *[net.eval()(z, base)[0] for net in heads.values()]]
    ]


@torch.no_grad()
def reconstruct(head, old, z, anchor):
    """Serving boundary. No other information is required, the anchor only rescales output."""
    if (
        z.ndim != 3
        or z.shape[1:] != (32, 256)
        or z.dtype != torch.float16
        or not torch.isfinite(z).all()
    ):
        raise ValueError("Expected saved full FP16 states")
    anchor = torch.as_tensor(anchor, dtype=torch.float64, device=z.device).reshape(
        -1, 1, 1
    )
    if len(anchor) != len(z) or not torch.isfinite(anchor).all() or anchor.min() <= 0:
        raise ValueError("One valid first open per state")
    y = head.eval()(z, old.eval()(z))[0]
    return anchor * torch.exp(y.double() / 1e4)


@torch.no_grad()
def outputs(heads, old, data, device):
    series = {n: [] for n in (*heads, "repinned")}
    for z in torch.as_tensor(data["memory"], device=device).split(8):
        base = old(z)
        for k in series:
            pin = k == "repinned"
            net = heads["free" if pin else k].eval()
            series[k].append(
                net(z, base, pin_at_inference=pin)[0].double().cpu().numpy()
            )
    x = data["truth"]
    data.update(
        {k: np.exp(np.concatenate(v) / 1e4) * x[:, :1, :1] for k, v in series.items()}
    )
    return data


def evaluate(cache, folder, heads, old, device, dest):
    out = {}
    for period in CFG["periods"]:
        data = outputs(heads, old, development(cache, folder, period), device)
        current = score.evaluate(data)
        np.savez_compressed(
            dest / f"price-{period}.npz",
            **{k: v for k, v in data.items() if k != "memory"},
        )
        out[str(period)] = current
        print(
            "Development",
            period,
            "min",
            {k: round(v["primary"]["mae"], 3) for k, v in current["metrics"].items()},
            flush=True,
        )
    return out
