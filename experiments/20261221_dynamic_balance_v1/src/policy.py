"""Two precommitted policies. Neither takes scenario, epoch label or scores from an arm."""

import numpy as np
from .identity import CFG


def stats(log):
    # Scores are computed before each reference update. No frozen semantic labels.
    z = np.asarray([x[0] for x in log], float)
    gain = []
    for j in range(5):
        y = np.concatenate([x[1][j][1].numpy() for x in log]).astype("f8")
        pred = np.concatenate([x[1][j][0].numpy() for x in log]).astype("f8")
        var = ((y - y.mean(0)) ** 2).sum()
        gain.append(float(1 - ((pred - y) ** 2).sum() / max(var, 1e-12)))
    accuracy = [
        gain[0],
        (gain[1] + gain[2]) / 2,
        gain[3],
        gain[4],
        1 - z[:, 4].mean() / np.log(2),
    ]
    return dict(
        share=z[:, 16:21].mean(0).tolist(),
        loss=z[:, :5].mean(0).tolist(),
        skill=np.clip(accuracy, 0, 1).tolist(),
    )


def bounded(base, m):
    lo, hi = 0.0, 2.0 / m.min()
    for _ in range(72):
        mid = (lo + hi) * 0.5
        if (base * np.clip(mid * m, 0.5, 2)).sum() > 1:
            hi = mid
        else:
            lo = mid
    return base * np.clip(0.5 * (lo + hi) * m, 0.5, 2)


def schedule(ref, base):
    w = np.array(base)
    p = np.array(CFG["weights"])
    init = np.maximum(ref[0]["loss"], 1e-12)
    all_rules = {k: [base] for k in ("fixed", "pace", "skill")}
    for z in ref[:-1]:
        rate = np.sqrt(np.maximum(z["loss"], 1e-12) / init)
        goal = p * rate / (p @ rate)
        s = np.maximum(z["share"], 1e-12)
        a = np.array(z["skill"])
        m = 1 + 4 * a * (1 - a) * np.clip(np.sqrt(p / s) - 1, 0, 1)
        for k, r in [
            ("fixed", w),
            ("pace", bounded(w, np.sqrt(goal / s))),
            ("skill", w * m / (w @ m)),
        ]:
            assert (
                abs(r.sum() - 1) < 1e-10
                and np.all(r >= 0.5 * w - 1e-12)
                and np.all(r <= 2 * w + 1e-12)
            )
            all_rules[k].append(r.tolist())
    # Hindsight control, never selectable. Is the time dependence useful at equal total weight?
    all_rules["mean"] = [np.mean(all_rules["skill"], axis=0).tolist()] * len(ref)
    all_rules["pace_mean"] = [np.mean(all_rules["pace"], axis=0).tolist()] * len(ref)
    return all_rules
