"""The numerical model can only consume the internally generated CPU fixtures here."""

import hashlib
import numpy as np
import torch
from .codec import Memory, synthetic, objective, unpack, wave, target
from .panel import anchor_code, question, fixed_views
from .search import P


def ident(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def gradients(losses, net):
    pars = list(net.write.parameters())

    def flat(vs):
        return torch.cat([v.flatten() for v in vs])

    g = torch.stack(
        [flat(torch.autograd.grad(k, pars, retain_graph=True)) for k in losses.unbind()]
    )
    return g, flat([v.detach().clone() for v in pars])


def trial(seed, full, learn=True):
    torch.manual_seed(seed)
    model = Memory()
    token = ident(model)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0025, weight_decay=0.01, foreach=False
    )
    rng = torch.Generator().manual_seed(197300)
    seen = hashlib.sha256()
    log = []
    hold = synthetic(P["synthetic_test"], 128, torch.Generator().manual_seed(9621))
    first = assess(model, hold)
    weights = torch.tensor([1.0, 0.5, 0.25, 0.1, 1.0])
    hist = []
    for step in range(P["screen_steps"]):
        batch = synthetic(P["synthetic_batch"], P["synthetic_length"] + 1, rng)
        seen.update(batch.numpy().tobytes())
        terms, byte, state = objective(model, batch, full, step)
        if not torch.isfinite(terms).all() or not torch.equal(unpack(byte), state):
            raise ValueError("nonfinite or soft bypass")
        watch = step in [0, 63, P["screen_steps"] - 1]
        if watch:
            g, before = gradients(terms, model)
        opt.zero_grad(set_to_none=True)
        (weights @ terms / weights.sum()).backward()
        if not learn:
            for param in model.write.parameters():
                param.grad = None
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        hist.append(terms.detach().numpy())
        if watch:
            after = torch.cat([v.detach().flatten() for v in model.write.parameters()])
            with torch.no_grad():
                post = objective(model, batch, full, step)[0]
            scales = g.norm(dim=1)
            if not torch.isfinite(g).all():
                raise ValueError("nonfinite writer gradient")
            unit = g / scales[:, None].clamp_min(1e-12)
            log.append(
                dict(
                    step=step + 1,
                    grad_norm=float(norm),
                    writer_norms=scales.tolist(),
                    cosine=(unit @ unit.T).tolist(),
                    dot_actual=(g @ (after - before)).tolist(),
                    before=terms.detach().tolist(),
                    after=post.tolist(),
                )
            )
    last = assess(model, hold)
    return dict(
        seed=seed,
        full=full,
        learn=learn,
        params=sum(p.numel() for p in model.parameters()),
        init=token,
        final=ident(model),
        exposure=seen.hexdigest(),
        steps=len(hist),
        initial=first,
        terminal=last,
        audits=log,
        first16=np.mean(hist[:16], 0).tolist(),
        last16=np.mean(hist[-16:], 0).tolist(),
    )


@torch.no_grad()
def assess(m, hold):
    # 47 and 59 both unseen in paired relation training. Take the same public reading
    # from both arms. It does not use the relationship head.
    m.eval()
    preds = []
    serial = []
    frozen_preds = []
    exceed = []
    comparison = []
    for x in hold.split(32):
        packed, z = m.encode(x)
        raw = packed.numpy().tobytes()
        assert len(raw) == len(x) * x.size(1)
        restored = unpack(
            torch.from_numpy(
                np.frombuffer(raw, dtype="u1").copy().reshape(packed.shape)
            )
        )
        assert torch.equal(z, restored)
        h = m.read(restored)
        q = wave(m.local_prices(h, restored))
        # A second metric uses the four predicted relation fields at unseen lengths.
        # Use the same H,L,C query at test in both training arms.
        comparison.append(
            m.comparisons(q[:, 11:58], q[:, 58:117], True).sigmoid().numpy()
        )
        # Reconstruct local lattice changes before accumulating. This avoids
        # turning a tiny continuous residual into a false strict inequality.
        rec = wave(m.local_prices(h, restored).round())
        preds.append(rec[:, :, [0, 1, 2, 0]].numpy())
        fixed_input = unpack(torch.from_numpy(anchor_code(x.numpy().astype("i8"))))
        base_read = wave(m.local_prices(m.read(fixed_input), fixed_input).round())
        frozen_preds.append(base_read[:, :, [0, 1, 2, 0]].numpy())
        serial.append(packed.numpy())
        exceed.append((q - (x[:, :, [3, 1, 2]] - x[:, :1, :1])).abs().mean().item())
    y = hold.numpy().astype("i8")
    p = np.concatenate(preds)
    code = np.concatenate(serial)
    fixed = anchor_code(y)
    assert np.array_equal(code // 28, fixed // 28)
    starts = np.full(len(y), 11)
    result = {}
    from .market import relation_profile, activity
    from .search import similarity, ranks

    def auc(views, real, side):
        # First half of generated charts supplies examples only. Test on the second.
        groups = real[:, 0]
        split = len(groups) // 2
        pools = [np.flatnonzero(groups[:split] == k) for k in (3, 2)]
        rng = np.random.default_rng(773 + side)
        n = min(16, *map(len, pools))
        assert n >= 4
        draw = np.array(
            [[rng.choice(pool, n, replace=False) for pool in pools] for _ in range(32)]
        )
        scores = {}
        for name, f in views.items():
            r = ranks(similarity(f[:split], f[split:]), draw)
            pos = r[groups[split:] == 3]
            neg = r[groups[split:] == 2]
            assert len(pos) > 0 and len(neg) > 0
            scores[name] = float(
                0.5 + 0.5 * np.sign(pos[:, None] - neg[None, :]).mean()
            )
        return dict(auc=scores, shots=n, cases=[len(pos), len(neg)])

    baselines = fixed_views(y)
    baselines["fixed_through_same_reader"] = np.concatenate(frozen_preds)
    profiles = {k: relation_profile(v[:, 11:117, 1:], 47) for k, v in baselines.items()}
    probs = np.concatenate(comparison)
    profiles.update(
        {
            "activity_" + k: relation_profile(v[:, 11:117, 1:], 47, True)
            for k, v in baselines.items()
        }
    )
    profiles["network"] = activity(probs)
    profiles["network_bins"] = np.concatenate(
        [g.mean(1) for g in np.array_split(probs, 8, axis=1)], axis=1
    )
    for side in [1, -1]:
        real = question(y, starts, side, 47, 59)
        guess = question(p, starts, side, 47, 59)
        delta = real[:, 0, None] == np.arange(4)
        correct = (real == guess).all(1)

        def macro(a):
            return float(((delta * a[:, None]).sum(0) / delta.sum(0)).mean())

        result[str(side)] = dict(
            joint=macro(correct),
            example=auc(profiles, real, side),
            baselines={
                k: macro((question(v, starts, side, 47, 59) == real).all(1))
                for k, v in baselines.items()
            },
            category=macro(real[:, 0] == guess[:, 0]),
            n=delta.sum(0).tolist(),
        )
    m.train()
    return dict(
        tasks=result,
        mae=float(np.mean(exceed)),
        change=float((code != fixed).mean()),
        distinct=int(len(np.unique(code))),
        sequence_hash=hashlib.sha256(code.tobytes()).hexdigest(),
    )


@torch.no_grad()
def probe():
    torch.manual_seed(71)
    net = Memory().eval()
    ctx = synthetic(3, 1023, torch.Generator().manual_seed(969))
    # One update per bar from cold start. Only rows 0 through 2 may change on
    # the old left edge: raw increments need one predecessor, the writer two.
    prev = None
    maximum = 0
    for t in range(1, 1024):
        win = ctx[:, max(0, t - 512) : t]
        now, z = net.encode(win)
        if prev is not None:
            if t <= 512:
                assert torch.equal(now[:, :-1], prev)
            else:
                assert torch.equal(now[:, 3:-1], prev[:, 4:])
                maximum = max(maximum, int((now[:, :-1] != prev[:, 1:]).sum(1).max()))
        prev = now
        if t in (1, 2, 16, 64, 511, 512, 513, 639, 1023):
            assert torch.equal(unpack(now), z) and torch.isfinite(net.read(z)).all()
    reference = ctx[:, :512].clone()
    altered = reference.clone()
    altered[:, 140:200] += 5000
    assert torch.equal(
        net.observation(reference, 140, 60), net.observation(altered, 140, 60)
    )
    # Same closes and all previous H/L equal. Change the first high above a boundary.
    q = torch.full((2, 512, 4), 100.0)
    q[:, 100, 1] = 102
    q[:, 120, 2] = 99
    q[0, 147, 1] = 103
    q[1, 147, 1] = 101
    q[:, 148] = 104
    history = q[:, 100:147][:, :, [3, 1, 2]]
    segment = q[:, 147:206][:, :, [3, 1, 2]]
    truth = target(history, segment, True)
    null = target(history, segment, False)
    assert torch.equal(null[0], null[1]) and not torch.equal(truth[0], truth[1])
    # A real collision of the fixed alphabet. Identical signs and positive
    # envelopes do not identify the H distance from an older boundary.
    encoded = net.encode(q)[0]
    assert torch.equal(encoded[0], encoded[1])
    # Positive control with H unchanged from the preceding bar.
    r = q.clone()
    r[1, 147, 1] = 100
    assert not torch.equal(net.encode(r)[0][0], net.encode(r)[0][1])
    return dict(
        shifts=511,
        prefixes=512,
        charts=3,
        old_rows_rewritten_max=maximum,
        mask_isolated=True,
        field_sensitive=True,
        collision_witness={
            "level": 102,
            "high": [103, 101],
            "close": [100, 100],
            "next_close": 104,
            "bytes_equal": True,
        },
        bytes=512,
        query_span=[47, 59],
        same_close_relation_changes=int((truth[0] != truth[1]).sum()),
    )


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trials = []
    for seed in P["seeds"]:
        for learn, full in [(False, False), (False, True), (True, False), (True, True)]:
            x = trial(seed, full, learn)
            trials.append(x)
            print(
                "Synthetic",
                seed,
                full,
                learn,
                x["terminal"]["change"],
                [
                    (t["joint"], t["example"]["auc"]["network"])
                    for t in x["terminal"]["tasks"].values()
                ],
                flush=True,
            )
        for b in trials[-3:]:
            a = trials[-4]
            assert (
                a["init"] == b["init"]
                and a["initial"] == b["initial"]
                and a["params"] == b["params"]
            )
        assert all(t["terminal"]["change"] == 0 for t in trials[-4:-2])
    assert len(set(t["exposure"] for t in trials)) == 1
    return dict(probe=probe(), trials=trials)
