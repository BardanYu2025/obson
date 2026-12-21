"""Paired readers. The decision policies cannot co-train a private decoder."""

import copy

import torch
from torch import nn

from .history import local, peak, placebo, random_pool, scene, take, targets
from .identity import CFG
from .parents import fingerprint


def mlp(n, out):
    return nn.Sequential(nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, out))


def questions(s):
    first = s.query[:, None, :].expand(-1, 2, -1)
    tasks = torch.eye(2, device=s.g.device).expand(len(first), 2, 2)
    return torch.cat([first, tasks], -1)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_map = mlp(37, 32)
        self.content = nn.Linear(32, 32, bias=False)
        self.answer = mlp(96, 4)

    def forward(self, g, q, evidence):
        # g [B,32], q [B,2,5], evidence [B,2,K,32]; no positions or policy flags.
        b = self.global_map(torch.cat([g[:, None, :].expand(-1, 2, -1), q], 2))
        h = self.content(evidence)
        b = b[:, :, None, :].expand_as(h)
        return self.answer(torch.cat([b, h, b * h], -1))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.ask = mlp(37, 32)
        self.key = mlp(10, 32)
        self.skip = nn.Parameter(torch.zeros(32))

    def forward(self, context, q, keys):
        # One normalization rule, per sample only. No shared batch statistics.
        context = context * torch.rsqrt(context.square().mean(1, keepdim=True) + 1e-6)
        a = self.ask(torch.cat([context[:, None, :].expand(-1, 2, -1), q], -1))
        k = self.key(keys)
        k = torch.cat([self.skip.expand(len(q), 1, 32), k], 1)
        return torch.bmm(a, k.transpose(1, 2)) / 32**0.5


def errors(guess, y):
    return (guess - y[:, :, None, :]).square().mean(-1)


def policy_loss(logits, cost):
    # Same counterfactual returns for all selectors. No derivative into the reader.
    utility = (cost[:, :, :1] - cost).detach()
    scale = utility.abs().mean((0, 2), keepdim=True).clamp_min(1e-6)
    return -(logits.softmax(-1) * utility / scale).sum(-1).mean()


def choose(policy, context, s):
    score = policy(context, questions(s), s.key)
    score = score.masked_fill(
        ~torch.cat([torch.ones_like(s.allowed[:, :1]), s.allowed], 1)[:, None, :],
        -torch.inf,
    )
    return score.argmax(-1) - 1


def routes(m, s, side, seed):
    # All policies use the same candidate mask. Only selected prices reach scoring.
    active = choose(m.policy["active"], s.g, s)
    fixed = choose(m.policy["fixed"], s.f, s)
    raw = choose(m.policy["untrained"], s.z, s)
    bad = choose(m.policy["active"], s.decoy, s)
    return dict(
        none=torch.full_like(active, -1),
        extreme=peak(s, side)[:, None].expand(-1, 2),
        fixed=fixed,
        active=active,
        untrained=raw,
        wrong_background=bad,
        random=random_pool(s, 1, seed).expand(-1, 2),
        replacement=torch.stack([placebo(s, a) for a in active.unbind(1)], 1),
        matched_random=torch.stack(
            [placebo(s, a, seed + 91027) for a in active.unbind(1)], 1
        ),
    )


class Study:
    def __init__(self, seed, models, device):
        self.seed, self.models, self.device = seed, models, device
        self.parent = [fingerprint(n) for n in models]
        torch.manual_seed(9000 + seed)
        self.reader = Reader().to(device)
        proto = Policy().to(device)
        self.policy = {
            k: copy.deepcopy(proto) for k in ("fixed", "active", "untrained")
        }
        self.trainable = dict(reader=self.reader, **self.policy)
        assert len({fingerprint(p) for p in self.policy.values()}) == 1
        self.opt = {
            k: torch.optim.AdamW(m.parameters(), lr=CFG["lr"], foreach=False)
            for k, m in self.trainable.items()
        }
        self.step = 0
        self.log = []
        self.curve = []
        self.assert_frozen()

    def assert_frozen(self):
        ids = [p.data_ptr() for m in self.trainable.values() for p in m.parameters()]
        assert len(set(ids)) == len(ids)
        for model, stamp in zip(self.models, self.parent):
            assert not model.training and fingerprint(model) == stamp
            assert all(
                not p.requires_grad and p.grad is None and p.data_ptr() not in ids
                for p in model.parameters()
            )

    def hashes(self):
        return {k: fingerprint(m) for k, m in self.trainable.items()}

    def advance(self, x, visible):
        assert self.step < CFG["steps"]
        for opt in self.opt.values():
            opt.zero_grad(set_to_none=True)
        both = []
        for side in (1, -1):
            s = scene(self.models, x, visible, side)
            q = questions(s)
            idx = random_pool(s, CFG["training_draws"], self.seed * 100000 + self.step)
            loc = local(s, idx)
            bank = torch.cat([torch.zeros_like(loc[:, :1]), loc], 1)
            pred = self.reader(s.g, q, bank[:, None, :, :].expand(-1, 2, -1, -1))
            cost = errors(pred, targets(x, visible, side))
            # Half the reader weight on no evidence, half on uniform evidence.
            reader = 0.5 * (cost[:, :, 0] + cost[:, :, 1:].mean(-1))
            score = [
                policy_loss(self.policy[k](ctx, q, take(s.key, idx)), cost)
                for k, ctx in [("fixed", s.f), ("active", s.g), ("untrained", s.z)]
            ]
            val = torch.stack([*reader.mean(0).unbind(), *score])
            both.append(val)
        losses = torch.stack(both).mean(0)
        (losses[:2].mean() + losses[2:].sum()).backward()
        norms = [
            nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            for m in self.trainable.values()
        ]
        result = torch.cat([losses.detach(), torch.stack(norms)])
        if not torch.isfinite(result).all():
            raise ValueError("invalid update")
        if not self.step:
            assert all(v > 0 for v in norms)
            assert all(
                p.grad is not None
                for m in self.trainable.values()
                for p in m.parameters()
            )
        for opt in self.opt.values():
            opt.step()
        self.step += 1
        self.log.append(result.tolist())

    def state(self):
        self.assert_frozen()
        return dict(
            seed=self.seed,
            parent=self.parent,
            hashes=self.hashes(),
            step=self.step,
            log=self.log,
            curve=self.curve,
            modules={k: m.state_dict() for k, m in self.trainable.items()},
            optimizers={k: o.state_dict() for k, o in self.opt.items()},
        )

    def load(self, v):
        assert (
            v["seed"] == self.seed
            and self.parent == v["parent"]
            and 0 < v["step"] <= CFG["steps"]
        )
        assert len(v["log"]) == v["step"]
        for k, m in self.trainable.items():
            m.load_state_dict(v["modules"][k], strict=True)
            opt = self.opt[k]

            def hyper():
                return {k: y for k, y in opt.param_groups[0].items() if k != "params"}

            ref = hyper()
            opt.load_state_dict(v["optimizers"][k])
            assert (
                len(opt.param_groups) == 1
                and hyper() == ref
                and set(opt.state) == set(m.parameters())
            )
            assert all(int(z["step"]) == v["step"] for z in opt.state.values())
        self.step, self.log, self.curve = v["step"], v["log"], v["curve"]
        assert self.hashes() == v["hashes"]
        self.assert_frozen()
