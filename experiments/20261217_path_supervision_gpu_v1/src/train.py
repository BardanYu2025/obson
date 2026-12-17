"""A common parent and three synchronized extensions. Inputs depend on step only."""

import copy
import hashlib
import time
import numpy as np
import torch
from .identity import CFG, sha, read, save, check
from .relative import relative
from .pack import write_state
from .lift import Screen
from .temporal import Cascade, Temporal, path_losses, targets

ARMS = tuple(CFG["arms"])
if ARMS != ("A", "B", "C"):
    raise ValueError("wrong order")


def fingerprint(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def quotes(bars, row):
    return bars["x"][row[:, None] + np.arange(513), :4]


def payload(q, index, device):
    if q.shape != (CFG["batch"], 513, 4):
        raise ValueError("paired mother shape")
    rng = np.random.default_rng([177062, index])
    x = torch.from_numpy(relative(q[:, 1:]))
    data = [
        torch.from_numpy(relative(q[:, :512])),
        x,
        torch.from_numpy(rng.integers(2, size=64)),
        torch.zeros(64, dtype=torch.bool),
        torch.from_numpy(rng.normal(size=x.shape)),
        *targets(x),
    ]
    h = hashlib.sha256()
    for t in data:
        h.update(t.numpy().tobytes())
    return tuple(t.to(device) for t in data), h.hexdigest()


def terms(model, batch, extended):
    losses, z = model.losses(*batch[:5], also_state=True)
    if extended:
        losses = torch.cat([losses, path_losses(z, *batch[5:])])
    return losses


def weights(arm, scale):
    if arm == "base":
        return CFG["weights"]
    pair = {"A": [0.0, 0.0], "B": [CFG["fixed"], 0.0], "C": [0.0, scale]}[arm]
    return [*CFG["weights"], *pair]


def trainable(m):
    return [p for p in m.parameters() if p.requires_grad]


def optimizer(m):
    return torch.optim.AdamW(
        trainable(m),
        lr=CFG["lr"],
        weight_decay=CFG["decay"],
        foreach=False,
        fused=False,
    )


def flatten(tensors):
    return torch.cat([v.detach().flatten() for v in tensors])


def gradient(t, params):
    return flatten(torch.autograd.grad(t, params, retain_graph=True))


def norm_pair(model, batch):
    params = trainable(model)
    losses = terms(model, batch, True)
    return [float(gradient(t, params).norm()) for t in losses[-2:]]


def update(model, opt, batch, arm, scale, audit):
    opt.zero_grad(set_to_none=True)
    loss = terms(model, batch, arm != "base")
    w = loss.new_tensor(weights(arm, scale))
    objective = loss @ w
    pars = trainable(model)
    if audit:
        jac = torch.stack([gradient(v, pars) for v in loss])
        before = flatten(pars)
        norms = jac.norm(dim=1)
        if not torch.isfinite(norms).all() or (norms <= 0).any():
            raise FloatingPointError("missing task gradient")
    objective.backward()
    detail = None
    if audit:
        grad = flatten(p.grad for p in pars)
        err = (grad - w @ jac).norm() / grad.norm().clamp_min(1e-18)
        if not float(err) < 1e-7:
            raise ArithmeticError("gradient decomposition")
    g = torch.nn.utils.clip_grad_norm_(
        pars, CFG["clip"], error_if_nonfinite=True, foreach=False
    )
    opt.step()
    if audit:
        unit = jac / norms[:, None]
        change = flatten(pars) - before
        if not torch.isfinite(change).all() or float(change.norm()) == 0:
            raise ArithmeticError("parameter update")
        detail = dict(
            norms=norms.tolist(),
            weights=w.tolist(),
            cosine=(unit @ unit.T).tolist(),
            gradient_error=float(err),
            dot_actual=(jac @ change).tolist(),
            delta_norm=float(change.norm()),
        )
    values = [*loss.detach().tolist(), float(objective.detach()), float(g)]
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite update")
    return values, detail


def initialized(seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Screen("centered")
    return model.to(device)


def extension(base, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1700 + seed)
        extra = Temporal()
    stage = copy.deepcopy(base).requires_grad_(False)
    stage.memory = Cascade(stage.memory, extra.to(next(base.parameters()).device))
    if sum(p.numel() for p in stage.memory.parameters()) != 1090820:
        raise ValueError("wrong architecture")
    return stage


def verify_optimizer(opt, steps):
    for group in opt.param_groups:
        if group["lr"] != CFG["lr"] or group["weight_decay"] != CFG["decay"]:
            raise ValueError("optimizer config")
        for p in group["params"]:
            state = opt.state.get(p, {})
            if steps == 0 and not state:
                continue
            if int(state["step"]) != steps or any(
                state[k].shape != p.shape for k in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError("optimizer step")


class Trial:
    def __init__(self, seed, device, base_steps, branch_steps):
        self.seed, self.device = seed, device
        self.limits = [base_steps, branch_steps]
        self.step = 0
        self.base = initialized(seed, device)
        self.base_init = fingerprint(self.base)
        self.base_opt = optimizer(self.base)
        self.models = {}
        self.opts = {}
        self.shared = {}
        self.logs = {k: [] for k in ("base", *ARMS)}
        self.audits = []
        self.stream = []
        self.scale = None
        self.calibration = None

    @property
    def total(self):
        return sum(self.limits)

    def fork(self):
        if self.step != self.limits[0] or self.models:
            raise ValueError("fork boundary")
        self.base.requires_grad_(False)
        template = extension(self.base, self.seed)
        self.models = {k: copy.deepcopy(template) for k in ARMS}
        self.opts = {k: optimizer(m) for k, m in self.models.items()}
        self.shared = dict(
            parent=fingerprint(self.base),
            initial={k: fingerprint(m) for k, m in self.models.items()},
        )
        if len(
            {v.data_ptr() for m in self.models.values() for v in m.parameters()}
        ) != sum(len(list(m.parameters())) for m in self.models.values()):
            raise ValueError("branch storage aliased")
        if len(set(self.shared["initial"].values())) != 1:
            raise ValueError("unpaired branch init")

    def calibrate(self, batches):
        # Formal calibration is part of the immutable protocol. No held-out data,
        # no optimization. Run once, after the actual parent has been trained.
        if self.scale is not None or self.step != self.limits[0]:
            raise ValueError("calibration boundary")
        reference = copy.deepcopy(self.models["A"])
        samples = [norm_pair(reference, batch) for batch in batches]
        if fingerprint(reference) != self.shared["initial"]["A"]:
            raise ValueError("calibration modified initial weights")
        b, c = np.median(samples, axis=0)
        if min(b, c) <= 1e-12 or not np.isfinite(samples).all():
            raise ValueError("path calibration")
        self.scale = float(CFG["fixed"] * b / c)
        self.calibration = samples

    def advance(self, q):
        if self.step >= self.total:
            raise ValueError("already complete")
        batch, token = payload(q, self.step, self.device)
        stage = self.step >= self.limits[0]
        within = self.step - (self.limits[0] if stage else 0)
        n = self.limits[int(stage)]
        audited = within in (0, n // 2 - 1, n - 1) or (within + 1) % 512 == 0
        models = self.models if stage else {"base": self.base}
        if stage and (self.scale is None or tuple(models) != ARMS):
            raise ValueError("unlocked paths")
        versions = [x._version for x in batch]
        for k, m in models.items():
            opt = self.opts[k] if stage else self.base_opt
            values, audit = update(m, opt, batch, k, self.scale, audited)
            if versions != [x._version for x in batch]:
                raise ValueError("in-place change of shared batch")
            self.logs[k].append(values)
            if audited:
                self.audits.append(dict(arm=k, step=within + 1, **audit))
        if stage and within == 0:
            first = np.asarray([self.logs[k][0][:8] for k in ARMS])
            if not np.array_equal(first, np.broadcast_to(first[0], first.shape)):
                raise ValueError("branch first forward differs")
        self.stream.append(token)
        self.step += 1
        if self.step == self.limits[0]:
            self.fork()

    def verify(self):
        b = min(self.step, self.limits[0])
        e = self.step - b
        if (
            self.step < 0
            or self.step > self.total
            or len(self.stream) != self.step
            or len(self.logs["base"]) != b
        ):
            raise ValueError("checkpoint index")
        verify_optimizer(self.base_opt, b)
        if (b == self.limits[0]) != bool(self.models):
            raise ValueError("wrong stage")
        if self.models:
            if (
                not self.scale
                or not np.isfinite(self.scale)
                or self.shared["parent"] != fingerprint(self.base)
            ):
                raise ValueError("changed parent/calibration")
            norms = np.median(self.calibration, axis=0)
            if self.scale != float(CFG["fixed"] * norms[0] / norms[1]):
                raise ValueError("incorrect scale")
            for arm in ARMS:
                m = self.models[arm]
                if len(self.logs[arm]) != e:
                    raise ValueError("asynchronous steps")
                verify_optimizer(self.opts[arm], e)
                if any(
                    fingerprint(a) != fingerprint(c)
                    for a, c in [
                        (self.base.memory, m.memory.base),
                        (self.base.change, m.change),
                        (self.base.fill, m.fill),
                    ]
                ):
                    raise ValueError("frozen module changed")

    def snapshot(self, plan):
        self.verify()
        return dict(
            plan=plan,
            seed=self.seed,
            limits=self.limits,
            step=self.step,
            initial=self.base_init,
            parent=self.base.state_dict(),
            base_optimizer=self.base_opt.state_dict(),
            shared=self.shared,
            scale=self.scale,
            calibration=self.calibration,
            models={k: m.state_dict() for k, m in self.models.items()},
            optimizers={k: o.state_dict() for k, o in self.opts.items()},
            logs=self.logs,
            audits=self.audits,
            stream=self.stream,
        )

    def load(self, state, plan):
        if self.step or (
            state["plan"],
            state["seed"],
            state["limits"],
            state["initial"],
        ) != (plan, self.seed, self.limits, self.base_init):
            raise ValueError("checkpoint ownership")
        self.base.load_state_dict(state["parent"])
        self.base_opt.load_state_dict(state["base_optimizer"])
        if state["step"] >= self.limits[0]:
            self.step = self.limits[0]
            self.fork()
            if self.shared != state["shared"]:
                raise ValueError("initial parameters")
            for k in ARMS:
                self.models[k].load_state_dict(state["models"][k])
                self.opts[k].load_state_dict(state["optimizers"][k])
        for key in ("scale", "calibration", "step", "logs", "audits", "stream"):
            setattr(self, key, state[key])
        self.verify()


def checkpoint(trial, folder, plan):
    previous = (
        read(folder / "latest.json") if (folder / "latest.json").is_file() else None
    )
    path = folder / f"step-{trial.step}.pt"
    write_state(path, trial.snapshot(plan))
    note = dict(
        plan=plan,
        seed=trial.seed,
        step=trial.step,
        file=path.name,
        sha256=sha(path),
        bytes=path.stat().st_size,
    )
    save(folder / "latest.json", note)
    # Keep the completed parent and current checkpoint. Rotate only the previous
    # snapshot signed by this run, after latest.json has been atomically replaced.
    if (
        previous
        and previous["plan"] == plan
        and previous["seed"] == trial.seed
        and previous["step"] not in (trial.step, trial.limits[0])
    ):
        old = folder / f"step-{int(previous['step'])}.pt"
        if (
            previous["file"] == old.name
            and old.is_file()
            and sha(old) == previous["sha256"]
        ):
            old.unlink()


def resume(trial, folder, plan):
    note = read(folder / "latest.json")
    if note["file"] != f"step-{int(note['step'])}.pt" or note["plan"] != plan:
        raise ValueError("foreign checkpoint")
    path = folder / note["file"]
    check(path, note)
    trial.load(torch.load(path, map_location="cpu", weights_only=True), plan)
    if trial.step != note["step"] or trial.seed != note["seed"]:
        raise ValueError("step identity")


def fit(trial, folder, plan, table, bars, first):
    if (folder / "latest.json").exists():
        resume(trial, folder, plan)
    start = trial.step
    print(f"Seed {trial.seed} restored {start} -> {trial.total}", flush=True)
    t = time.monotonic()
    while trial.step < trial.total:
        trial.advance(quotes(bars, table[trial.step]))
        if trial.step == 1 and first != trial.logs["base"][0]:
            raise ValueError("preflight first update mismatch")
        if trial.step == trial.limits[0]:
            trial.calibrate(
                payload(quotes(bars, row), i, trial.device)[0]
                for i, row in enumerate(
                    table[trial.step : trial.step + CFG["calibration_batches"]],
                    trial.step,
                )
            )
            print(
                "Frozen common parent and three identical initializations",
                trial.shared,
                "C weight",
                trial.scale,
                flush=True,
            )
        if trial.step % CFG["checkpoint"] == 0 or trial.step in (
            trial.total,
            trial.limits[0],
        ):
            checkpoint(trial, folder, plan)
        if trial.step % CFG["log"] == 0 or trial.step in (
            1,
            trial.limits[0] + 1,
            trial.total,
        ):
            n = max(0, trial.step - trial.limits[0])
            names = ARMS if n else ("base",)
            summary = {
                k: np.mean(trial.logs[k][-CFG["log"] :], 0).round(6).tolist()
                for k in names
            }
            print(
                f"seed {trial.seed} base {min(trial.step, trial.limits[0])}/{trial.limits[0]} branches {n}/{trial.limits[1]} elapsed {(time.monotonic() - t) / 3600:.2f}h",
                summary,
                flush=True,
            )
    trial.verify()
    if trial.logs["base"][0] != first:
        raise ValueError("preflight identity")
