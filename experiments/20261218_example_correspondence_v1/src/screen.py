import time
import json
import sys
import hashlib
import copy
from pathlib import Path
import numpy as np
import torch
from .example import gen, training, tests
from .model import Record, objective
from .measure import match, ci, read, controls

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/design.json").read_text())


def fingerprint(m):
    return hashlib.sha256(
        b"".join(v.numpy().tobytes() for v in m.state_dict().values())
    ).hexdigest()


@torch.no_grad()
def evaluate(m, arm, x, y, ix):
    def freeze(z):
        z = z.half().numpy()
        return np.frombuffer(z.tobytes(), dtype="<f2").reshape(z.shape).astype("f8")

    # write before inspecting the example addresses
    z = freeze(torch.cat([m(v, arm != "time") for v in x.split(8)]))
    e = freeze(torch.cat([m(v, arm != "time") for v in y.split(16)])).reshape(
        len(x), 2, 96, 12
    )
    a = read(z, ix)
    return match(a, e, 8), match(a, e[::-1], 8)


def main(dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dest.mkdir(parents=True, exist_ok=False)
    for seed in CFG["seeds"]:
        g = gen(50 + seed)
        torch.manual_seed(seed)
        base = Record()
        initial = fingerprint(base)
        arms = {key: copy.deepcopy(base) for key in CFG["arms"]}
        assert all(fingerprint(m) == initial for m in arms.values())
        opt = {
            k: torch.optim.AdamW(
                m.parameters(), lr=0.0015, weight_decay=0.01, foreach=False
            )
            for k, m in arms.items()
        }
        h = hashlib.sha256()
        meta = dict(
            seed=seed,
            initial=initial,
            parameters=sum(p.numel() for p in base.parameters()),
        )
        log = []
        start = time.monotonic()
        for i in range(1, 1 + CFG["steps"]):
            data = training(g)
            for v in data:
                h.update(v.numpy().tobytes())
            for name, m in arms.items():
                opt[name].zero_grad(set_to_none=True)
                terms = objective(m, name, *data)
                if i in (1, CFG["steps"]):
                    grad = [
                        float(
                            torch.autograd.grad(v, m.stem.weight, retain_graph=True)[
                                0
                            ].norm()
                        )
                        for v in terms
                    ]
                    assert min(grad) > 0
                    meta[name + str(i)] = grad
                if name == "stop":
                    terms = torch.cat([terms[:3], terms[3:].detach()])
                (terms @ terms.new_tensor(CFG["weights"])).backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    m.parameters(), 1, error_if_nonfinite=True
                )
                opt[name].step()
                log.append([i, *terms.detach().tolist(), float(norm)])
            if i % 40 == 0:
                print(seed, i, round(time.monotonic() - start, 2), flush=True)
        meta["stream"] = h.hexdigest()
        meta["fingerprints"] = {k: fingerprint(m) for k, m in arms.items()}
        x, y, ix = tests(gen(27318))
        ix = ix.numpy()
        scores = controls(
            read(x.double().numpy(), ix), y.double().numpy().reshape(len(x), 2, 96, 4)
        )
        for k, m in dict(**arms, zero=base).items():
            scores[k], scores[k + "_wrong"] = evaluate(m, k, x, y, ix)
        meta["scores"] = {k: ci(s) for k, s in scores.items()}
        meta["gain"] = {
            k: ci(scores["price"] - s) for k, s in scores.items() if k != "price"
        }
        print(seed, {k: round(a[0], 4) for k, a in meta["scores"].items()}, flush=True)
        torch.save(
            {k: v.state_dict() for k, v in arms.items()}, dest / f"{seed}-artificial.pt"
        )
        np.savez_compressed(dest / f"{seed}.npz", **scores)
        np.save(dest / f"{seed}-loss.npy", np.asarray(log))
        (dest / f"{seed}.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
