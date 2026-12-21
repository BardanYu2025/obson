"""One input, four optimizers. Only gradient switches differ."""

import copy
import hashlib
import torch
from .attention import Memory
from .data import batch
from .identity import CFG
from .train import update


def fingerprint(net):
    h = hashlib.sha256()
    for key, val in net.state_dict().items():
        h.update(key.encode())
        h.update(val.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class Matrix:
    def __init__(self, seed, device, weights=None):
        self.weights = tuple(CFG["weights"] if weights is None else weights)
        if (
            len(self.weights) != 5
            or not all(0 < x < 1 for x in self.weights)
            or abs(sum(self.weights) - 1) > 1e-10
        ):
            raise ValueError("invalid shared loss weights")
        torch.manual_seed(seed)
        base = Memory().to(device)
        self.device = device
        self.seed = seed
        self.step = 0
        self.log = []
        self.observations = {}
        self.nets = {k: copy.deepcopy(base) for k in CFG["arms"]}
        self.opts = {
            k: torch.optim.AdamW(v.parameters(), lr=CFG["lr"], foreach=False)
            for k, v in self.nets.items()
        }
        self.initial = fingerprint(base)
        assert self.hashes() == {k: self.initial for k in CFG["arms"]}
        assert len(
            {p.data_ptr() for net in self.nets.values() for p in net.parameters()}
        ) == len(self.nets) * len(list(base.parameters()))
        assert all(not opt.state for opt in self.opts.values())

    def hashes(self):
        return {k: fingerprint(n) for k, n in self.nets.items()}

    def advance(self, data, addresses, inspect=False):
        if self.step >= CFG["steps"]:
            raise ValueError("budget exhausted")
        b = batch(data, addresses[self.step])
        versions = [x._version for x in b]
        rows = {}
        for k, flags in CFG["arms"].items():
            values, audit = update(
                self.nets[k], self.opts[k], b, flags, inspect, self.weights
            )
            assert versions == [x._version for x in b]
            if inspect:
                assert [v > 0 for v in audit] == [True, True, True, *flags], (k, audit)
            rows[k] = values
            if audit:
                self.observations.setdefault(str(self.step + 1), {})[k] = audit
        if self.step == 0:
            assert len(set(self.hashes().values())) == len(self.nets)
            assert all(rows[k][:5] == rows["A"][:5] for k in rows)
            # Independent head clipping: all five readers receive identical updates at step one.
            ref = self.nets["A"].parts()
            for net in self.nets.values():
                for a, z in zip(ref[1:], net.parts()[1:]):
                    assert all(torch.equal(u, v) for u, v in zip(a, z))
        self.step += 1
        self.log.append(rows)
        return rows

    def state(self):
        return dict(
            step=self.step,
            seed=self.seed,
            weights=self.weights,
            initial=self.initial,
            log=self.log,
            observations=self.observations,
            models={k: v.state_dict() for k, v in self.nets.items()},
            optimizers={k: v.state_dict() for k, v in self.opts.items()},
            hashes=self.hashes(),
        )

    def restore(self, s):
        if tuple(s["weights"]) != self.weights:
            raise ValueError("checkpoint loss weights changed")
        assert s["seed"] == self.seed and s["initial"] == self.initial
        assert len(s["log"]) == s["step"] and 0 <= s["step"] <= CFG["steps"]
        self.log, self.step, self.observations = s["log"], s["step"], s["observations"]
        for k in self.nets:
            self.nets[k].load_state_dict(s["models"][k], strict=True)
            opt = self.opts[k]
            ref = {j: v for j, v in opt.param_groups[0].items() if j != "params"}
            opt.load_state_dict(s["optimizers"][k])
            assert (
                len(opt.param_groups) == 1
                and {j: v for j, v in opt.param_groups[0].items() if j != "params"}
                == ref
            )
            assert set(opt.state) == (
                set(self.nets[k].parameters()) if self.step else set()
            )
            assert opt.param_groups[0]["lr"] == CFG["lr"]
            assert all(int(p["step"]) == self.step for p in opt.state.values())
        assert self.hashes() == s["hashes"]
