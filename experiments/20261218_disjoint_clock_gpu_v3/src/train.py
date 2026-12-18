"""Synchronous four-way training. The only arm inputs are in core.objective/effective."""

import copy
import hashlib

import numpy as np
import torch

from .core import WEIGHT, Memory, effective, prepare
from .data import digest
from .identity import CFG
from .panel import raw_batch

ARMS = tuple(CFG["arms"])
if ARMS != ("prior", "aligned", "disjoint", "stop"):
    raise ValueError("protocol order")


def fingerprint(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def chain(previous, arrays):
    h = hashlib.sha256(previous.encode())
    for x in arrays:
        h.update(digest(x).encode())
    return h.hexdigest()


def planned_stream(seed, bars, p):
    # Hash the actual scaled prices and both masks, not only addresses.
    h = hashlib.sha256(str(seed).encode()).hexdigest()
    for i in range(CFG["steps"]):
        h = chain(h, raw_batch(bars, p, seed, i))
    return h


def update(model, opt, batch, arm, audit):
    opt.zero_grad(set_to_none=True)
    terms = model.objective(batch, arm)
    if not torch.isfinite(terms).all():
        raise FloatingPointError("non-finite terms")
    actual = effective(terms, arm)
    weights = terms.new_tensor(WEIGHT)
    total = weights @ actual
    params = [p for k, p in model.named_parameters() if not k.startswith("probe.")]
    if audit:
        layer = model.stem.weight
        before = layer.detach().clone()
        g = torch.stack(
            [
                torch.autograd.grad(t, layer, retain_graph=True)[0].flatten()
                for t in terms
            ]
        )
        norms = g.norm(dim=1)
        if not (norms[:-1] > 0).all() or norms[-1] != 0:
            raise ArithmeticError("expected seven gradients and one detached probe")
        w = weights.clone()
        if arm == "stop":
            w[3] = w[6] = 0.0
        # Accumulate upstream once. Half-cast rounding makes a sum of
        # separately backpropagated components only approximate.
        expected = torch.autograd.grad(terms, layer, grad_outputs=w, retain_graph=True)[
            0
        ].flatten()
        cast_gap = (
            (g * w[:, None]).sum(0) - expected
        ).norm() / expected.norm().clamp_min(1e-12)
    total.backward()
    if audit:
        err = (layer.grad.flatten() - expected).norm() / expected.norm().clamp_min(
            1e-12
        )
        if not torch.isfinite(err) or err > 5e-4:
            raise ArithmeticError("unexpected gradient")
    grad = torch.nn.utils.clip_grad_norm_(params, CFG["clip"], error_if_nonfinite=True)
    extra = torch.nn.utils.clip_grad_norm_(
        model.probe.parameters(), CFG["clip"], error_if_nonfinite=True
    )
    opt.step()
    info = None
    if audit:
        delta = model.stem.weight.detach() - before
        info = dict(
            before=terms.detach().tolist(),
            gradient_norms=norms.tolist(),
            active_weights=w.tolist(),
            residual=float(err),
            individual_cast_gap=float(cast_gap),
            delta_norm=float(delta.norm()),
            weighted_dot=((g * w[:, None]) @ delta.flatten()).tolist(),
        )
        if not (0 < info["delta_norm"] < float("inf")):
            raise ArithmeticError("no finite update")
    trace = torch.cat(
        (terms.detach(), torch.stack([total.detach(), grad, extra]))
    ).tolist()
    return trace, info


class Trial:
    def __init__(self, seed, device):
        if seed not in CFG["seeds"]:
            raise ValueError("seed")
        torch.manual_seed(seed)
        self.seed = seed
        self.device = device
        net = Memory(CFG["width"])
        self.init = fingerprint(net)
        self.models = {a: copy.deepcopy(net).to(device) for a in ARMS}
        self.opt = {
            a: torch.optim.AdamW(
                m.parameters(), lr=CFG["lr"], weight_decay=CFG["decay"], foreach=False
            )
            for a, m in self.models.items()
        }
        if len(
            {p.data_ptr() for m in self.models.values() for p in m.parameters()}
        ) != len(ARMS) * len(list(net.parameters())):
            raise ValueError("shared optimizer storage")
        if any(fingerprint(m) != self.init for m in self.models.values()):
            raise ValueError("unequal initialization")
        self.i = 0
        self.trace = []
        self.audit = []
        self.history = []
        self.snapshots = {}
        self.stream = hashlib.sha256(str(seed).encode()).hexdigest()

    def advance(self, arrays):
        if self.i >= CFG["steps"]:
            raise ValueError("step budget")
        if not all(np.isfinite(x).all() for x in arrays):
            raise ValueError("batch")
        # One batch on device. No per-arm RNG, resampling, normalization or masks.
        batch = prepare(tuple(torch.as_tensor(x, device=self.device) for x in arrays))
        new_stream = chain(self.stream, arrays)
        idx = self.i + 1
        check = idx == 1 or idx % CFG["audit_every"] == 0
        scores, details = {}, {}
        versions = [x._version for x in batch]
        for arm in ARMS:
            scores[arm], details[arm] = update(
                self.models[arm], self.opt[arm], batch, arm, check
            )
        if versions != [x._version for x in batch]:
            raise ValueError("mutated shared data")
        if idx == 1:
            for i in (0, 1, 2, 4, 5, 7):
                if len({s[i] for s in scores.values()}) != 1:
                    raise ValueError("unpaired first loss")
            if scores["disjoint"][:9] != scores["stop"][:9]:
                raise ValueError("stop forward")
        self.i = idx
        self.stream = new_stream
        self.trace.append(scores)
        if check:
            self.audit.append(dict(step=idx, stream=self.stream, arms=details))

    def next(self, bars, p):
        self.advance(raw_batch(bars, p, self.seed, self.i))

    def capture(self):
        if self.i not in CFG["marks"] or self.i in self.snapshots:
            raise ValueError("missing or duplicate measurement")
        # q and h are immutable. Retain all fitted tensors but no activation cache.
        self.snapshots[self.i] = {
            arm: {
                "sha": fingerprint(net),
                "params": {
                    k: v.detach().cpu().clone() for k, v in net.named_parameters()
                },
            }
            for arm, net in self.models.items()
        }

    def replay_point(self, i, arm):
        frame = self.snapshots[i][arm]
        net = copy.deepcopy(self.models[arm])
        with torch.no_grad():
            if set(frame["params"]) != set(dict(net.named_parameters())):
                raise ValueError("snapshot parameters")
            for name, param in net.named_parameters():
                param.copy_(frame["params"][name])
        if fingerprint(net) != frame["sha"]:
            raise ValueError("snapshot fingerprint")
        return net.eval()

    def state(self, token):
        return dict(
            plan=token,
            seed=self.seed,
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device)
            if self.device.type == "cuda"
            else None,
            initial=self.init,
            step=self.i,
            stream=self.stream,
            trace=self.trace,
            audit=self.audit,
            history=self.history,
            snapshots=self.snapshots,
            nets={k: m.state_dict() for k, m in self.models.items()},
            opt={k: o.state_dict() for k, o in self.opt.items()},
        )

    def load(self, v, token):
        if (v["plan"], v["seed"], v["initial"]) != (token, self.seed, self.init):
            raise ValueError("foreign state")
        torch.set_rng_state(v["cpu_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(v["cuda_rng"], self.device)
        self.i = v["step"]
        if not 1 <= self.i <= CFG["steps"] or self.i != len(v["trace"]):
            raise ValueError("incomplete steps")
        self.stream, self.trace, self.audit, self.history = (
            v[k] for k in ("stream", "trace", "audit", "history")
        )
        self.snapshots = v["snapshots"]
        if set(v["nets"]) != set(ARMS) or set(v["opt"]) != set(ARMS):
            raise ValueError("incomplete matrix")
        for arm, net in self.models.items():
            net.load_state_dict(v["nets"][arm], strict=True)
            opt = self.opt[arm]
            opt.load_state_dict(v["opt"][arm])
            group = opt.param_groups[0]
            if group["lr"] != CFG["lr"] or group["weight_decay"] != CFG["decay"]:
                raise ValueError("changed optimizer")
            if len(opt.state) != len(list(net.parameters())) or any(
                st["step"].item() != self.i for st in opt.state.values()
            ):
                raise ValueError("optimizer count")


def log_step(t):
    print(
        f"seed {t.seed} step {t.i}/{CFG['steps']} losses",
        {a: round(v[8], 5) for a, v in t.trace[-1].items()},
        flush=True,
    )
