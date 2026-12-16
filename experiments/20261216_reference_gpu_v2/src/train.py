"""Lockstep updates. One materialized batch and one completed step counter per pair."""

import hashlib
import math
import time
import numpy as np
import torch
from .data import raw, as_inputs, digest
from .net import Memory
from .facts import shared, losses
from .identity import CFG, read, save, sha, check
from .pack import write_state

ARMS = tuple(CFG["arms"])


def fingerprint(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def tensors(inputs, device):
    return tuple(torch.from_numpy(v).to(device) for v in inputs)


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


def norm_report(model, terms, require_flow):
    h = tuple(model.record.parameters())
    u = tuple(model.summary.parameters())

    def norm(vs):
        return sum(float(v.detach().square().sum()) for v in vs if v is not None) ** 0.5

    out = []
    for term in terms:
        grads = torch.autograd.grad(term, h + u, retain_graph=True, allow_unused=True)
        out.append([norm(grads[: len(h)]), norm(grads[len(h) :])])
    if (
        not np.isfinite(out).all()
        or require_flow
        and any(sum(row) <= 0 for i, row in enumerate(out) if i != 1)
    ):
        raise ArithmeticError("A task does not reach the encoder")
    return out


class Pair:
    def __init__(self, seed, device):
        self.device = device
        self.seed = seed
        self.models = []
        self.optimizers = []
        for arm in ARMS:
            torch.manual_seed(seed)
            m = Memory(arm)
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
        common = shared(batch)
        snapshots = tuple(x._version for x in common)
        records = []
        for m, opt in zip(self.models, self.optimizers, strict=True):
            m.train()
            opt.param_groups[0]["lr"] = learning
            opt.zero_grad(set_to_none=True)
            loss, parts, sim = losses(m, common, self.step)
            if audit:
                self.audit.append(
                    dict(step=k, arm=m.arm, norms=norm_report(m, parts, k == 1))
                )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                m.parameters(), CFG["clip"], error_if_nonfinite=True
            )
            opt.step()
            records.append(
                torch.cat(
                    [
                        parts.detach(),
                        torch.stack(
                            [
                                loss.detach(),
                                norm.detach(),
                                0.5 + 0.5 * sim.detach().sign().mean(),
                            ]
                        ),
                    ]
                )
            )
            if snapshots != tuple(x._version for x in common):
                raise RuntimeError("arm mutated common batch")
        result = torch.stack(records).cpu()
        if not torch.isfinite(result).all():
            raise FloatingPointError("loss or gradient")
        self.history.append(result.tolist())
        self.step = k

    def verify(self):
        if len(self.history) != self.step or not 0 <= self.step <= CFG["updates"]:
            raise ValueError("history")
        for m, opt, arm in zip(self.models, self.optimizers, ARMS, strict=True):
            if m.arm != arm or (
                self.step and opt.param_groups[0]["lr"] != rate(self.step)
            ):
                raise ValueError("mode/rate")
            if self.step and len(opt.state) != len(list(m.parameters())):
                raise ValueError("missing AdamW moments")
            if any(int(q["step"].item()) != self.step for q in opt.state.values()):
                raise ValueError("asymmetric AdamW budget")
            if not all(torch.isfinite(p).all() for p in m.parameters()):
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
        if state["arms"] != list(ARMS):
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
        f"seed={pair.seed} first+current {pair.step} -> {len(table)} from {pair.initial[:12]}",
        flush=True,
    )
    while pair.step < len(table):
        tic = time.monotonic()
        inputs = tensors(as_inputs(raw(bars, table[pair.step])), pair.device)
        pair.advance(inputs, audit=pair.step in (0, len(table) - 1))
        if pair.step == 1:
            np.testing.assert_array_equal(pair.history[0], expected_first)
        pair.elapsed += time.monotonic() - tic
        if pair.step % CFG["log"] == 0 or pair.step == 1:
            values = np.mean(pair.history[-CFG["log"] :], axis=0)
            print(
                f"seed={pair.seed} paired step={pair.step}/{len(table)} lr={rate(pair.step):.6g} first/current loss={values[:, 7].round(5).tolist()} elapsed={pair.elapsed / 60:.1f}min",
                flush=True,
            )
        if pair.step % CFG["checkpoint"] == 0 or pair.step == len(table):
            pair.checkpoint(folder, plan, table)
    if pair.step != CFG["updates"]:
        raise ValueError("not terminal")
    return read(folder / "latest.json")
