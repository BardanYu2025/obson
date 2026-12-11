"""Exact full-batch task gradients and their relation to the actual AdamW update."""

import math
import torch

from .common import DESIGN
from .loss import LABELS


class TrainingInstability(RuntimeError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def stability_check(state, norm, step):
    if not math.isfinite(norm) or norm > DESIGN["max_gradient_norm"]:
        raise TrainingInstability(
            "Unsafe gradient; optimizer step was not applied",
            {"step": step, "preclip_norm": norm if math.isfinite(norm) else None},
        )
    history = state.setdefault("reference_norms", [])
    if len(history) < DESIGN["gradient_reference_steps"]:
        history.append(norm)
        state["consecutive_high"] = 0
    else:
        reference = sorted(history)[len(history) // 2]
        limit = max(10.0, DESIGN["relative_gradient_limit"] * reference)
        state["consecutive_high"] = (
            state.get("consecutive_high", 0) + 1 if norm > limit else 0
        )
        if state["consecutive_high"] >= DESIGN["gradient_repeat_limit"]:
            raise TrainingInstability(
                "Sustained gradient growth; optimizer step was not applied",
                {
                    "step": step,
                    "preclip_norm": norm,
                    "reference_median": reference,
                    "limit": limit,
                    "consecutive_high": state["consecutive_high"],
                },
            )
    state["last_preclip_norm"] = norm


def summarize(matrix):
    matrix = matrix.detach().cpu().double()
    norms = matrix.diag().clamp_min(0).sqrt()
    cosines = [
        [
            (
                float(matrix[i, j] / (norms[i] * norms[j]))
                if norms[i] > 0 and norms[j] > 0
                else None
            )
            for j in range(len(LABELS))
        ]
        for i in range(len(LABELS))
    ]
    return {"gram": matrix.tolist(), "norms": norms.tolist(), "cosines": cosines}


class GradientAudit:
    def __init__(self, net):
        named = list(net.named_parameters())
        self.params = [p for _, p in named]
        self.slices = []
        offset = 0
        for name, p in named:
            self.slices.append((name, offset, offset + p.numel()))
            offset += p.numel()
        self.g = torch.zeros(
            (len(LABELS), offset), device=self.params[0].device, dtype=torch.float32
        )
        self.state_gram = torch.zeros(
            (len(LABELS), len(LABELS)), device=self.g.device, dtype=torch.float64
        )
        self.state_gradients = []
        self.before = None
        self.windows = 0

    def capture_existing(self, task, state_gradient):
        for (_, lo, hi), p in zip(self.slices, self.params):
            if p.grad is not None:
                self.g[task, lo:hi].copy_(p.grad.detach().reshape(-1))
        self.state_gradients.append(state_gradient.detach().double().reshape(-1))
        self.windows = len(state_gradient)

    def combine(self):
        z = torch.stack(self.state_gradients)
        self.state_gram = z @ z.T
        for (_, lo, hi), p in zip(self.slices, self.params):
            p.grad = self.g[:, lo:hi].sum(0).reshape_as(p).clone()
        del self.state_gradients

    def before_step(self):
        encoder_signal = self.g.new_zeros(len(LABELS), dtype=torch.float64)
        for name, lo, hi in self.slices:
            if name.startswith("encoder."):
                encoder_signal += self.g[:, lo:hi].double().square().sum(1)
        if not torch.isfinite(encoder_signal).all() or (encoder_signal <= 0).any():
            raise TrainingInstability(
                "Missing/invalid mandatory encoder signal; no update applied", {}
            )
        self.before = torch.empty_like(self.g[0])
        discrepancy, actual_norm = (
            self.g.new_zeros((), dtype=torch.float64),
            self.g.new_zeros((), dtype=torch.float64),
        )
        for (_, lo, hi), p in zip(self.slices, self.params):
            self.before[lo:hi].copy_(p.detach().reshape(-1))
            actual = p.grad.detach().double().reshape(-1)
            summed = self.g[:, lo:hi].sum(0).double()
            discrepancy += (actual - summed).square().sum()
            actual_norm += actual.square().sum()
        self.sum_relative_error = float(
            (discrepancy / actual_norm.clamp_min(1e-30)).sqrt()
        )

    def after_step(self, preclip_norm, clip):
        matrices = {
            k: self.state_gram.new_zeros((len(LABELS), len(LABELS)))
            for k in ("all", "encoder", "decoder", "auxiliary")
        }
        dots = {k: self.state_gram.new_zeros(len(LABELS)) for k in matrices}
        delta_norm = self.state_gram.new_zeros(())
        for (name, lo, hi), p in zip(self.slices, self.params):
            section = (
                "encoder"
                if name.startswith("encoder.")
                else (
                    "auxiliary"
                    if name.startswith(("delta_head.", "similarity_head."))
                    else "decoder"
                )
            )
            # Chunked FP64 accumulation avoids another full-size double precision copy.
            flat = p.detach().reshape(-1)
            for start in range(lo, hi, 1 << 20):
                end = min(hi, start + (1 << 20))
                g = self.g[:, start:end].double()
                delta = (flat[start - lo : end - lo] - self.before[start:end]).double()
                gm, gd = g @ g.T, g @ delta
                for label in ("all", section):
                    matrices[label] += gm
                    dots[label] += gd
                delta_norm += delta.square().sum()
        record = {
            "tasks": list(LABELS),
            "weighted": True,
            "windows": self.windows,
            "state": summarize(self.state_gram),
            "parameters": {k: summarize(v) for k, v in matrices.items()},
            "task_dot_actual_adamw_delta": {k: v.tolist() for k, v in dots.items()},
            "actual_adamw_delta_norm": float(delta_norm.sqrt()),
            "preclip_global_norm": preclip_norm,
            "clip_multiplier": min(1.0, clip / (preclip_norm + 1e-6)),
            "task_sum_vs_actual_gradient_relative_error": self.sum_relative_error,
            "gradient_sum_check_scope": "Audited per-task sum versus assigned update gradient; direct-graph and normal-path equivalence checked separately in synthetic tests.",
            "interpretation": "Weighted full logical batch; includes weight decay in actual delta. A negative dot is a first-order descent prediction, not a measured task improvement.",
        }
        del self.g, self.before
        return record
