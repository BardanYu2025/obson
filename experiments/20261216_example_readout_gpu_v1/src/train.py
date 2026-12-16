"""Lockstep updates. One materialized batch and one completed step counter per pair."""

import hashlib
import math
import time
import numpy as np
import torch
from .data import digest
from .encoding import batch as materialize
from .net import Reader
from .objective import forward, total, inspect
from .identity import CFG, read, save, sha, check
from .pack import write_state

ARMS = tuple(CFG["arms"])


def fingerprint(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def rate(k):
    if not 1 <= k <= CFG["updates"]:
        raise ValueError("budget")
    n = CFG["warmup"]
    return CFG["lr"] * (
        k / n
        if k <= n
        else 0.55 + 0.45 * math.cos(math.pi * (k - n) / (CFG["updates"] - n))
    )


def rng_state(device):
    return dict(
        cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


class Pair:
    def __init__(self, seed, device, alpha):
        self.alpha = float(alpha)
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("coefficient")
        self.device = device
        self.seed = seed
        self.models = []
        self.optimizers = []
        for arm in ARMS:
            torch.manual_seed(seed)
            m = Reader()
            if self.models:
                m.load_state_dict(self.models[0].state_dict(), strict=True)
            if sum(p.numel() for p in m.parameters()) != CFG["parameters"]:
                raise ValueError("architecture")
            m.to(device)
            self.models.append(m)
            self.optimizers.append(
                torch.optim.AdamW(
                    m.parameters(),
                    lr=CFG["lr"],
                    weight_decay=CFG["decay"],
                    foreach=False,
                    fused=False,
                )
            )
        if ARMS != ("control", "example"):
            raise ValueError("arm order")
        self.initial = fingerprint(self.models[0])
        if self.initial != fingerprint(self.models[1]):
            raise ValueError("different initial states")
        self.step = 0
        self.history = []
        self.audit = []
        self.elapsed = 0.0

    def advance(self, batch, audit=False):
        k = self.step + 1
        learning = rate(k)
        versions = [x._version for x in batch.values()]
        records = []
        for arm, m, opt in zip(ARMS, self.models, self.optimizers, strict=True):
            m.train()
            opt.param_groups[0]["lr"] = learning
            opt.zero_grad(set_to_none=True)
            terms, taps, activity = forward(m, batch, self.step)
            loss = total(terms, self.alpha, arm == "example")
            if audit:
                pars, before, mat, base, report = inspect(m, terms, taps)
            loss.backward()
            if audit:
                grad = torch.cat([p.grad.detach().flatten() for p in pars])
                expected = base + (self.alpha * mat[-1] if arm == "example" else 0)
                err = (grad - expected).norm() / (
                    base.norm() + self.alpha * mat[-1].norm()
                ).clamp_min(1e-12)
                if not torch.isfinite(err) or err > 2e-4:
                    raise ArithmeticError("Unexpected gradient")
                report.update(
                    relative_gradient_residual=err.item(),
                    rate_grad=m.act.weight.grad.norm(dim=1).tolist(),
                    tau_grad=m.tau.grad.tolist(),
                )
            norm = torch.nn.utils.clip_grad_norm_(
                m.parameters(), CFG["clip"], error_if_nonfinite=True, foreach=False
            )
            opt.step()
            if audit:
                delta = torch.cat([p.detach().flatten() for p in pars]) - before
                report.update(step=k, arm=arm, dot_update=(mat @ delta).tolist())
                self.audit.append(report)
            records.append(
                torch.cat([torch.stack([*terms, loss, norm]).detach(), activity])
            )
            if versions != [x._version for x in batch.values()]:
                raise RuntimeError("mutated shared batch")
            del terms, taps, loss
        result = torch.stack(records).cpu()
        if not torch.isfinite(result).all():
            raise FloatingPointError("loss or gradient")
        if k == 1 and not torch.equal(result[0, :7], result[1, :7]):
            raise ValueError("initial forward differs")
        self.history.append(result.tolist())
        self.step = k

    def verify(self):
        if len(self.history) != self.step or not 0 <= self.step <= CFG["updates"]:
            raise ValueError("history")
        for m, opt in zip(self.models, self.optimizers, strict=True):
            if self.step and opt.param_groups[0]["lr"] != rate(self.step):
                raise ValueError("mode/rate")
            if self.step and len(opt.state) != len(list(m.parameters())):
                raise ValueError("missing AdamW moments")
            if any(int(q["step"].item()) != self.step for q in opt.state.values()):
                raise ValueError("asymmetric AdamW budget")
            if not all(
                torch.isfinite(p).all()
                for p in [
                    *m.parameters(),
                    *[v for state in opt.state.values() for v in state.values()],
                ]
            ):
                raise FloatingPointError("parameters")

    def checkpoint(self, folder, plan, table):
        self.verify()
        f = folder / f"step-{self.step}.pt"
        data = dict(
            seed=self.seed,
            step=self.step,
            plan=plan,
            initial=self.initial,
            arms=list(ARMS),
            alpha=self.alpha,
            states=[m.state_dict() for m in self.models],
            optimizers=[opt.state_dict() for opt in self.optimizers],
            rng=rng_state(self.device),
            history=self.history,
            audit=self.audit,
            elapsed=self.elapsed,
        )
        write_state(f, data)
        record = dict(
            plan=plan,
            seed=self.seed,
            step=self.step,
            file=f.name,
            sha256=sha(f),
            bytes=f.stat().st_size,
            initial=self.initial,
            final=[fingerprint(m) for m in self.models],
            exposure=digest(table[: self.step]),
        )
        save(folder / "latest.json", record)
        return record

    def restore(self, folder, plan, table):
        record = read(folder / "latest.json")
        step = record["step"]
        if (
            not 0 <= step <= len(table)
            or record["file"] != f"step-{step}.pt"
            or record["exposure"] != digest(table[:step])
        ):
            raise ValueError("invalid step/address receipt")
        f = folder / record["file"]
        check(f, record)
        state = torch.load(f, map_location="cpu", weights_only=True)
        for key, expected in dict(
            plan=plan, seed=self.seed, step=step, initial=self.initial
        ).items():
            if record[key] != expected or state[key] != expected:
                raise ValueError(key)
        if state["arms"] != list(ARMS) or state["alpha"] != self.alpha:
            raise ValueError("arms")
        for m, opt, s, o in zip(
            self.models,
            self.optimizers,
            state["states"],
            state["optimizers"],
            strict=True,
        ):
            m.load_state_dict(s, strict=True)
            opt.load_state_dict(o)
        self.history, self.step, self.audit, self.elapsed = (
            state["history"],
            step,
            state["audit"],
            state["elapsed"],
        )
        if record["final"] != [fingerprint(m) for m in self.models]:
            raise ValueError("weights")
        self.verify()
        torch.set_rng_state(state["rng"]["cpu"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["rng"]["gpu"], self.device)


def fit(pair, bars, table, folder, plan, initial, expected_first):
    if pair.initial != initial:
        raise ValueError("preflight identity")
    if (folder / "latest.json").exists():
        pair.restore(folder, plan, table)
    else:
        pair.checkpoint(folder, plan, table)
    print(
        f"seed={pair.seed} control+example {pair.step} -> {len(table)} from {pair.initial[:12]}",
        flush=True,
    )
    while pair.step < len(table):
        tic = time.monotonic()
        inputs = materialize(bars, table[pair.step], pair.step, pair.device)
        pair.advance(inputs, audit=pair.step in (0, 63, 1023, 2047, len(table) - 1))
        if pair.step == 1:
            np.testing.assert_array_equal(pair.history[0], expected_first)
        pair.elapsed += time.monotonic() - tic
        if pair.step % CFG["log"] == 0 or pair.step == 1:
            values = np.mean(pair.history[-CFG["log"] :], axis=0)
            print(
                f"seed={pair.seed} paired step={pair.step}/{len(table)} lr={rate(pair.step):.6g} control/example loss={values[:, 6].round(5).tolist()} grad={values[:, 7].round(4).tolist()} elapsed={pair.elapsed / 60:.1f}min",
                flush=True,
            )
        if pair.step % CFG["checkpoint"] == 0 or pair.step == len(table):
            pair.checkpoint(folder, plan, table)
    if pair.step != CFG["updates"]:
        raise ValueError("not terminal")
    return read(folder / "latest.json")
