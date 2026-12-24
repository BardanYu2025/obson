import sys
import math
import time
import hashlib
import torch
from .identity import CFG, verify, emit, ROOT, read, sha
from .paired import paired, diagnose
from .series import batch, events
from .net import State
from .measure import metrics


def digest(m):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in m.parameters())
    ).hexdigest()


def gradients(m, price, query):
    # Exclude the separately clipped question reader.
    params = [p for k, p in m.named_parameters() if not k.startswith("ask.")]

    def flatten(loss):
        grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
        return torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).flatten()
                for g, p in zip(grads, params)
            ]
        )

    p = flatten(price)
    q = flatten(query)
    return dict(price=p.norm().item(), query=q.norm().item(), dot=(p @ q).item())


def main(arm, seed):
    rev = verify()
    assert seed in CFG["seeds"] and arm in CFG["arms"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    torch.manual_seed(seed)
    m = State("P" if arm == "P" else "J")
    rec = dict(
        arm=arm,
        seed=seed,
        release=rev,
        init=digest(m),
        params=sum(p.numel() for p in m.parameters()),
        torch=torch.__version__,
    )
    g = torch.Generator().manual_seed(110000 + seed)
    h = torch.Generator().manual_seed(130000 + seed)
    opt = torch.optim.AdamW(m.parameters(), lr=CFG["lr"], weight_decay=0.01)
    params = [p for k, p in m.named_parameters() if not k.startswith("ask.")]
    sched = CFG["event_lengths"]
    stream = hashlib.sha256()
    original = hashlib.sha256()
    first = hashlib.sha256()
    quotes = hashlib.sha256()
    log = []
    grad = {}
    sums = torch.zeros(2, dtype=torch.float64)
    for i in range(CFG["steps"]):
        n = sched[i % len(sched)]
        x = batch(g, i)
        q = events(h, CFG["event_tokens"] // n, n)
        original.update(x.numpy().tobytes())
        original.update(q.numpy().tobytes())
        quotes.update(x.numpy().tobytes())
        first.update(q[: len(q) // 2].numpy().tobytes())
        q = paired(q, arm)
        stream.update(x.numpy().tobytes())
        stream.update(q.numpy().tobytes())
        lr = CFG["end_lr"] + (CFG["lr"] - CFG["end_lr"]) * 0.5 * (
            1 + math.cos(math.pi * i / (CFG["steps"] - 1))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        price, query = m.losses(x, q)
        assert torch.isfinite(price + query)
        if i % 128 in (0, 1, 2, 3) or i == CFG["steps"] - 1:
            grad[str(i + 1)] = gradients(m, price, query)
        (price + query).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(m.ask.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sums += torch.tensor([price.item(), query.item()], dtype=torch.float64)
        if (i + 1) % 512 == 0:
            log.append((sums / 512).tolist())
            print(arm, seed, i + 1, log[-1], time.monotonic() - start, flush=True)
            sums.zero_()
    m.eval()
    rec.update(
        original=original.hexdigest(),
        paired_base=first.hexdigest(),
        quotes=quotes.hexdigest(),
        data=stream.hexdigest(),
        last=digest(m),
        steps=i + 1,
        gates=m.gates.detach().tolist(),
        losses=log,
        gradients=grad,
    )
    parent = read(ROOT / "configs/parents.json")[f"{m.arm}-{seed}"]
    assert rec["original"] == parent["data"] and rec["init"] == parent["init"]
    if arm in CFG["original_arms"]:
        assert all(rec[k] == v for k, v in parent.items())
    dest = ROOT / "runs" / f"{arm}-{seed}.pt"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("xb") as o:
        torch.save(
            dict(
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                seed=seed,
                arm=arm,
                release=rev,
                x_rng=g.get_state(),
                q_rng=h.get_state(),
                step=i + 1,
            ),
            o,
        )
    saved = torch.load(dest, map_location="cpu", weights_only=True)
    copy = State(m.arm)
    copy.load_state_dict(saved["model"], strict=True)
    copy.eval()
    assert digest(copy) == rec["last"] and saved["step"] == CFG["steps"]
    assert torch.equal(copy.encode(x), m.encode(x))
    rec.update(
        weights_sha=sha(dest),
        metrics=metrics(copy),
        paired=diagnose(copy),
        seconds=time.monotonic() - start,
    )
    emit(f"{arm}-{seed}.json", rec)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
