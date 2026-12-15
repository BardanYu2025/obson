"""An optimizer pair always consumes one immutable question in lockstep."""

import copy
import hashlib
import math
import random
import numpy as np
import torch
from .data import windows
from .identity import CFG, check, read, save, sha
from .model import Memory, prepare_features, labels, losses
from .pack import write_state

ARMS = ("control", "position")


def digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def lr(step):
    w = CFG["warmup"]
    if step <= w:
        return CFG["lr"] * step / w
    return CFG["lr"] * (0.55 + 0.45 * math.cos(math.pi * (step - w) / (CFG["steps"] - w)))


def rng_state(device):
    key, arr, i, flag, value = np.random.get_state()
    return dict(
        cpu=torch.random.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        python=random.getstate(),
        numpy=(key, arr.tolist(), i, flag, value),
    )


def set_rng(s, device):
    torch.random.set_rng_state(s["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(s["cuda"], device)
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])


def norm(vs):
    return torch.stack([v.detach().float().square().sum() for v in vs]).sum().sqrt()


def gradient_report(net, weighted):
    params = tuple(net.parameters())
    by_task = []
    for v in weighted.unbind():
        g = torch.autograd.grad(v, params, retain_graph=True)
        by_task.append(torch.stack([norm(g[j : j + 4]) for j in (0, 4, 8)]))
    return torch.stack(by_task)


class Pair:
    def __init__(self, seed, device):
        if tuple(CFG["arms"]) != ARMS or seed not in CFG["seeds"]:
            raise ValueError("Protocol")
        self.device = device
        self.seed = seed
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        net = Memory()
        self.initial = digest(net.state_dict())
        self.models = [copy.deepcopy(net).to(device) for _ in ARMS]
        self.opts = [
            torch.optim.AdamW(
                m.parameters(),
                lr=CFG["lr"],
                weight_decay=CFG["weight_decay"],
                foreach=False,
                fused=False,
            )
            for m in self.models
        ]
        if not all(digest(m.state_dict()) == self.initial for m in self.models):
            raise ValueError("Start mismatch")
        if any(
            a.data_ptr() == b.data_ptr()
            for a, b in zip(*(m.parameters() for m in self.models), strict=True)
        ):
            raise ValueError("Aliased parameters")
        self.step = 0
        self.chain = bytes(32).hex()
        self.history = []

    def update(self, bars, q, audit=False):
        idx = self.step + 1
        if idx > CFG["steps"]:
            raise ValueError("Extra update")
        features = prepare_features(
            torch.tensor(windows(bars, q.rows[:, 3]), device=self.device, dtype=torch.float32)
        )
        target = labels(q, self.device)
        rate = lr(idx)
        pack = []
        for i, (m, opt) in enumerate(zip(self.models, self.opts, strict=True)):
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad(set_to_none=True)
            z = m.write(features, bool(i))
            pred = m.query(z, q.start, q.end, q.lag, q.lag)
            terms = losses(pred, target, q.end - q.start, q.lag)
            weighted = terms * terms.new_tensor(CFG["weights"])
            if idx == 1:
                if i == 0:
                    base = (z.detach(), *pred, terms)
                elif not all(torch.equal(a, b) for a, b in zip(base, (z, *pred, terms), strict=True)):
                    raise ValueError("Zero-update mismatch")
            extra = []
            if audit:
                extra.append(gradient_report(m, weighted).flatten())
            weighted.sum().backward()
            if audit:
                extra.append(
                    torch.stack(
                        [norm([m.order[0].weight.grad[:, 48:], m.amplitude[0].weight.grad[:, 48:]])]
                    )
                )
            g = torch.nn.utils.clip_grad_norm_(
                m.parameters(), CFG["clip"], error_if_nonfinite=True, foreach=False
            )
            pack.append(torch.cat([terms.detach(), g.reshape(1), *extra]))
        values = torch.stack(pack).cpu().numpy()
        if not np.isfinite(values).all() or np.max(values[:, 3]) > CFG["loss_grad_limit"]:
            raise FloatingPointError("Unstable update")
        record = dict(
            step=idx,
            lr=rate,
            token=q.token,
            terms=values[:, :3].tolist(),
            pre_clip=values[:, 3].tolist(),
        )
        if audit:
            if values[0, -1] != 0:
                raise ValueError("Position leakage in control")
            record.update(
                task_by_branch=values[:, 4:13].reshape(2, 3, 3).tolist(),
                child_grad=values[:, -1].tolist(),
            )
            prev = [[v.detach().clone() for v in m.parameters()] for m in self.models]
        for opt in self.opts:
            opt.step()
        if audit:
            record["actual_update"] = [
                norm([v.detach() - a for v, a in zip(m.parameters(), old, strict=True)]).item()
                for m, old in zip(self.models, prev, strict=True)
            ]
            if not all(math.isfinite(x) and x > 0 for x in record["actual_update"]):
                raise ValueError("No finite update")
        self.step = idx
        self.chain = hashlib.sha256(bytes.fromhex(self.chain + q.token)).hexdigest()
        self.history.append(record)
        return record

    def checkpoint(self, folder, plan, items, prefix):
        t = self.step
        if t < 1 or prefix[t] != self.chain:
            raise ValueError("Exposure chain")
        value = dict(
            plan=plan,
            seed=self.seed,
            step=t,
            initial=self.initial,
            chain=self.chain,
            history=self.history,
            states=[m.state_dict() for m in self.models],
            optimizers=[o.state_dict() for o in self.opts],
            rng=rng_state(self.device),
            last_rows=items[t - 1].rows.tolist(),
            next_token=items[t].token if t < len(items) else None,
        )
        path = folder / f"step-{t}.pt"
        previous = read(folder / "latest.json") if (folder / "latest.json").exists() else None
        if previous and previous["step"] >= t:
            raise ValueError("Refusing to overwrite committed pair")
        write_state(path, value)
        note = dict(
            file=path.name,
            step=t,
            sha256=sha(path),
            bytes=path.stat().st_size,
            models=[digest(m.state_dict()) for m in self.models],
        )
        save(folder / "latest.json", note)
        if previous:
            (folder / f"step-{int(previous['step'])}.pt").unlink(missing_ok=True)
        return note

    def restore(self, folder, plan, items=None, prefix=None):
        note = read(folder / "latest.json")
        t = note["step"]
        path = folder / f"step-{t}.pt"
        if not 1 <= t <= CFG["steps"] or note["file"] != path.name:
            raise ValueError("Step")
        check(path, note)
        v = torch.load(path, map_location="cpu", weights_only=True)
        if (v["plan"], v["seed"], v["step"], v["initial"]) != (plan, self.seed, t, self.initial):
            raise ValueError("Checkpoint identity")
        if len(v["history"]) != t:
            raise ValueError("Missing updates")
        chain = bytes(32).hex()
        for j, row in enumerate(v["history"], 1):
            if row["step"] != j or not math.isclose(row["lr"], lr(j), rel_tol=1e-12):
                raise ValueError("Wrong schedule")
            chain = hashlib.sha256(bytes.fromhex(chain + row["token"])).hexdigest()
        if chain != v["chain"]:
            raise ValueError("Replay history")
        if items is not None and (
            chain != prefix[t]
            or v["last_rows"] != items[t - 1].rows.tolist()
            or v["next_token"] != (items[t].token if t < len(items) else None)
        ):
            raise ValueError("Address mismatch")
        for m, o, w, h, stamp in zip(
            self.models, self.opts, v["states"], v["optimizers"], note["models"], strict=True
        ):
            m.load_state_dict(w, strict=True)
            o.load_state_dict(h)
            if (
                digest(m.state_dict()) != stamp
                or len(o.state) != len(list(m.parameters()))
                or any(int(a["step"]) != t for a in o.state.values())
            ):
                raise ValueError("Bad optimizer or weights")
        set_rng(v["rng"], self.device)
        self.step, self.chain, self.history = t, chain, v["history"]
        return note
