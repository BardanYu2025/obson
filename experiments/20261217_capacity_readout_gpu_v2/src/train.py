"""A paired update is the unit of progress. Every view is identical across arms."""

import copy
import math
import hashlib
import torch
import numpy as np
from .identity import CFG
from .model import Tasks, WEIGHTS
from .panel import raw_batch

ARMS = ("A", "B")


def fingerprint(net):
    out = hashlib.sha256()
    for k, v in net.state_dict().items():
        out.update(k.encode())
        out.update(v.detach().cpu().contiguous().numpy().tobytes())
    return out.hexdigest()


def schedule(i):
    if i <= CFG["warmup"]:
        return CFG["lr"] * i / CFG["warmup"]
    angle = math.pi * (i - CFG["warmup"]) / (CFG["steps"] - CFG["warmup"])
    return CFG["lr"] * (
        CFG["floor"] + (1 - CFG["floor"]) * (0.5 + 0.5 * math.cos(angle))
    )


def tensors(batch, device):
    return tuple(torch.from_numpy(x).to(device) for x in batch)


def finite(t):
    if not torch.isfinite(t).all():
        raise FloatingPointError("non-finite")


def gradient(terms, weights, net, raw, code):
    # Only the nine concat projections are the common gradient audit subspace.
    shared = [b.pair.weight for b in net.encoder.layers]
    by_task = []
    upstream = []
    for term in terms:
        grad = torch.autograd.grad(term, [raw, *shared], retain_graph=True)
        upstream.append(grad[0].flatten())
        by_task.append(torch.cat([g.flatten() for g in grad[1:]]))
    g = torch.stack(by_task)
    norms = g.norm(dim=1)
    finite(norms)
    if (norms[:-1] == 0).any() or norms[-1] != 0:
        raise ArithmeticError("expected seven live gradients and detached monitor")
    w = g * weights[:, None]
    gram = w @ w.T
    direction = torch.nn.functional.normalize(w, dim=1)
    audit = dict(
        grad=norms.tolist(),
        weighted=w.norm(dim=1).tolist(),
        gram=gram.tolist(),
        cosine=(direction @ direction.T).tolist(),
        state_norm=code.detach().norm(dim=-1).mean().item(),
        upstream_per_term=torch.stack(upstream).norm(dim=1).tolist(),
    )
    before = torch.cat([p.detach().flatten() for p in shared])
    return shared, before, w, audit, weights @ torch.stack(upstream)


def update(net, basis, opt, batch, i, inspect):
    lr = schedule(i)
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    terms, raw, code = net(batch, basis)
    weights = terms.new_tensor(WEIGHTS)
    total = terms @ weights
    finite(total)
    audit = None
    upstream = None
    if inspect:
        shared, before, g, audit, upstream = gradient(terms, weights, net, raw, code)
    total.backward()
    if inspect:
        actual = torch.cat([p.grad.flatten() for p in shared])
        residual = (actual - g.sum(0)).norm() / actual.norm().clamp_min(1.0e-12)
        if not torch.isfinite(residual) or residual > 2.0e-4:
            raise ArithmeticError("combined gradient mismatch")
        audit["relative_gradient_error"] = residual.item()
    main = [p for k, p in net.named_parameters() if not k.startswith("amplitude.")]
    n = torch.nn.utils.clip_grad_norm_(main, CFG["clip"], error_if_nonfinite=True)
    diag = torch.nn.utils.clip_grad_norm_(
        net.amplitude.parameters(), CFG["clip"], error_if_nonfinite=True
    )
    opt.step()
    if inspect:
        with torch.no_grad():
            step = torch.cat([p.flatten() for p in shared]) - before
            after = net(batch, basis)[0]
            finite(after)
            audit.update(
                before=terms.detach().tolist(),
                after=after.tolist(),
                lr=lr,
                step=i,
                dot_actual=(g @ step).tolist(),
                delta_norm=step.norm().item(),
                upstream=upstream.norm().item(),
                clip_input=n.item(),
                amplitude_clip_input=diag.item(),
            )
    return (
        torch.cat([terms.detach(), torch.stack([total.detach(), n, diag])]).tolist(),
        audit,
        upstream,
    )


class Trial:
    def __init__(self, seed, device):
        self.seed = seed
        self.device = device
        self.i = 0
        self.trace = []
        self.audit = []
        self.history = []
        gen = torch.Generator().manual_seed(CFG["basis_seed"])
        self.q = (
            torch.linalg.qr(
                torch.randn(
                    CFG["width"], CFG["width"], generator=gen, dtype=torch.float64
                )
            )[0]
            .float()
            .contiguous()
        )
        torch.manual_seed(seed)
        net = Tasks(d=CFG["width"], heads=CFG["heads"])
        self.init = fingerprint(net)
        self.models = {"A": net.to(device), "B": copy.deepcopy(net)}
        self.opt = {
            k: torch.optim.AdamW(
                m.parameters(), lr=CFG["lr"], weight_decay=CFG["decay"], foreach=False
            )
            for k, m in self.models.items()
        }
        self.bases = {
            k: self.q[:, :n].contiguous().to(device)
            for k, n in zip(ARMS, (CFG["compact"], CFG["width"]), strict=True)
        }
        if fingerprint(self.models["B"]) != self.init:
            raise ArithmeticError("initial weights")

    def advance(self, inputs, inspect=None):
        batch = tensors(inputs, self.device)
        self.i += 1
        if self.i > CFG["steps"]:
            raise ValueError("past end")
        if inspect is None:
            inspect = self.i == 1 or self.i % CFG["audit_every"] == 0
        row = {}
        gradients = {}
        audit = {}
        for k in ARMS:
            row[k], audit[k], gradients[k] = update(
                self.models[k], self.bases[k], self.opt[k], batch, self.i, inspect
            )
        self.trace.append(row)
        if inspect:
            audit["upstream_cosine"] = torch.nn.functional.cosine_similarity(
                gradients["A"], gradients["B"], dim=0
            ).item()
            self.audit.append(audit)

    def next(self, bars, p):
        self.advance(raw_batch(bars, p, self.seed, self.i))

    def state(self, token):
        return dict(
            seed=self.seed,
            plan=token,
            step=self.i,
            init=self.init,
            q=self.q,
            models={k: v.state_dict() for k, v in self.models.items()},
            opt={k: v.state_dict() for k, v in self.opt.items()},
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device)
            if self.device.type == "cuda"
            else None,
            trace=self.trace,
            audit=self.audit,
            history=self.history,
        )

    def load(self, state, token):
        if (
            state["plan"] != token
            or self.seed != state["seed"]
            or state["init"] != self.init
            or not torch.equal(self.q, state["q"])
        ):
            raise ValueError("resume identity")
        self.i = state["step"]
        self.trace, self.audit, self.history = (
            state[k] for k in ("trace", "audit", "history")
        )
        if len(self.trace) != self.i or not 0 <= self.i <= CFG["steps"]:
            raise ValueError("step counter")
        for k in ARMS:
            self.models[k].load_state_dict(state["models"][k], strict=True)
            self.opt[k].load_state_dict(state["opt"][k])
            if self.i:
                if len(self.opt[k].state) != len(list(self.models[k].parameters())):
                    raise ValueError("missing moments")
                if any(v["step"].item() != self.i for v in self.opt[k].state.values()):
                    raise ValueError("AdamW counter")
        torch.set_rng_state(state["rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)


def log_step(t):
    row = {k: np.mean([r[k] for r in t.trace[-32:]], 0).round(5).tolist() for k in ARMS}
    print(
        f"seed={t.seed} step={t.i}/{CFG['steps']} lr={schedule(t.i):.3g}",
        row,
        flush=True,
    )
