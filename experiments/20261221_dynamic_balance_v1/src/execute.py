"""CPU synthetic screen. Each job has a separate, immutable path."""

import sys
import time
import json
import hashlib
from pathlib import Path
import torch
import numpy as np
from .matrix import Matrix, fingerprint
from .identity import seal, CFG
from .data import plan
from .calibration import calibrate, validate
from .market import calibration_data, tape, C
from .train import update, loss
from .policy import stats, schedule
from .score import assess, summarize

CPU = torch.device("cpu")
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def save(f, r):
    f.write_text(json.dumps(r, allow_nan=False, sort_keys=True) + "\n")


def read(f):
    return json.loads(f.read_text())


def attenuation(scene, step):
    return 0.125 if scene == "weak" and step >= C["interval"] else 1.0


def fast(net, opt, b, flags, w, factor):
    opt.zero_grad(set_to_none=True)
    terms = loss(net, b, flags, atten=factor)
    (terms @ terms.new_tensor(w)).backward()
    for params in net.parts():
        torch.nn.utils.clip_grad_norm_(params, CFG["clip"], error_if_nonfinite=True)
    opt.step()
    return terms.detach().tolist()


def anchor(root):
    seq = {s: plan(s, 5726) for s in C["seeds"]}
    obj = calibrate(calibration_data(), seq, CPU)
    validate(obj, seq)
    save(root / "base.json", obj)


def design(scene, root):
    coeff = read(root / "base.json")["decision"]["weights"]
    items, signature = tape(scene)
    m = Matrix(C["shadow"], CPU, coeff)
    info = []
    records = []
    for step, b in enumerate(items):
        probe = []
        row, _ = update(
            m.nets["D"],
            m.opts["D"],
            b,
            (True, True),
            weights=coeff,
            probe=probe,
            atten=attenuation(scene, step),
        )
        records.append((row, probe))
        if len(records) == C["interval"]:
            info.append(stats(records))
            records.clear()
    save(
        root / (scene + ".json"),
        dict(
            signature=signature,
            initial=m.initial,
            reference=info,
            weights=schedule(info, coeff),
        ),
    )


def run(scene, policy, seed, root):
    design = read(root / (scene + ".json"))
    weights = design["weights"][policy]
    t = time.monotonic()
    plans, identity = tape(scene)
    assert identity == design["signature"]
    m = Matrix(seed, CPU)
    assert m.initial != design["initial"]
    snapshots = []
    trace = []
    grads = []
    hashes = []
    for step, b in enumerate(plans):
        epoch = step // C["interval"]
        w = weights[epoch]
        version = [u._version for u in b]
        row = []
        for arm, gate in CFG["arms"].items():
            model, opt = m.nets[arm], m.opts[arm]
            factor = attenuation(scene, step)
            if (step + 1) % 16 == 0 or step == 0:
                detail, _ = update(model, opt, b, gate, weights=w, atten=factor)
                row.append(detail)
            else:
                row.append(fast(model, opt, b, gate, w, factor))
            assert version == [u._version for u in b]
        trace.append([x[:5] for x in row])
        if step == 0:
            assert np.array_equal(np.array(trace[0]), np.tile(trace[0][0], (4, 1)))
            assert len(set(m.hashes().values())) == 4
        if len(row[0]) == 61:
            grads.append(row)
        if (step + 1) % C["interval"] == 0:
            hashes.append(m.hashes())
            snapshots.append(
                {
                    k: {
                        name: v.detach().clone() for name, v in net.state_dict().items()
                    }
                    for k, net in m.nets.items()
                }
            )
    seconds = time.monotonic() - t
    dest = root / f"{scene}-{policy}-{seed}"
    torch.save(
        dict(
            states=snapshots,
            initial=m.initial,
            hashes=hashes,
            weights=weights,
            seed=seed,
            policy=policy,
            scene=scene,
        ),
        dest.with_suffix(".pt"),
    )
    # All weights are now immutable. Score the same probe addresses at each snapshot.
    results = []
    for h, snapshot in zip(hashes, snapshots):
        values = []
        for k, net in m.nets.items():
            net.load_state_dict(snapshot[k])
            assert h[k] == fingerprint(net)
            values.append(assess(net.eval(), scene))
        results.append(values)
    np.savez_compressed(
        dest.with_suffix(".npz"),
        scores=np.asarray(results),
        gradient=np.asarray(grads),
        loss=np.asarray(trace),
    )
    save(
        dest.with_suffix(".json"),
        dict(
            scene=scene,
            policy=policy,
            seed=seed,
            initial=m.initial,
            epochs=hashes,
            seconds=seconds,
            elapsed=time.monotonic() - t,
            tape=identity,
            weights=weights,
            files={
                s: hashlib.sha256(dest.with_suffix(s).read_bytes()).hexdigest()
                for s in (".pt", ".npz")
            },
            scores=summarize(np.asarray(results).sum(-2)).tolist(),
        ),
    )


def main():
    seal()
    root = Path(__file__).resolve().parents[1] / "runs" / "screen"
    root.mkdir(exist_ok=True, parents=True)
    kind, *args = sys.argv[1:]
    if kind == "base":
        anchor(root)
    elif kind == "schedule":
        design(args[0], root)
    elif kind == "trial":
        run(args[0], args[1], int(args[2]), root)
    else:
        raise ValueError(kind)
    print("complete", kind, *args, flush=True)


if __name__ == "__main__":
    main()
