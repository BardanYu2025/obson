"""One preregistered opportunity and intervention screen in frozen top fives."""

from pathlib import Path
import sys
import numpy as np
from base import ensure, verify, read, save, digest
from window import windows
from matched import batch, both, decide
from support import panel, npfile, bands
from recall import witness, original
from evidence import both_sides, sims, safe, paired_gain, WIDTHS

METHODS = ("873-A", "874-A", "price")
TASKS = ("order", "background", "turns")


def observe(a):
    features = [[], [], []]
    truths = {}
    for j in range(0, len(a), 384):
        b = a[j : j + 384]
        for f, y in zip(features, both_sides(b[:, :, 1:3]), strict=True):
            f.append(y)
        for k, v in (witness(b[:, 1::2, ::3]) | original(b)).items():
            truths.setdefault(k, []).append(v)
    return [np.vstack(f) for f in features], {
        k: np.vstack(truths[k]) for k in TASKS + ("legacy",)
    }


def second_panel(w):
    q, h, t = batch(w)
    y, f = observe(w.a)
    votes = decide(np.stack([both(x, q, h) for x in y], axis=2))
    ok = (votes.max(2) == votes.min(2)) & (votes[:, :, 0] != 0)
    pref = np.where(ok, votes[:, :, 0], 0)
    out = {"digest": digest([q.tolist(), h.tolist()])}
    for k, m in [("main", q[:, 0] < w.m + w.n), ("reserved", q[:, 0] >= w.m + w.n)]:
        sub = out[k] = dict(
            total=int(m.sum()),
            active=int(ok[m].sum()),
            comparable=int((ok.all(1) & m).sum()),
        )
        for key in TASKS:
            truth = decide(both(f[key], q, h))
            align = pref * truth
            r = sub[key] = {
                "one_better": int((align[m] > 0).sum()),
                "one_worse": int((align[m] < 0).sum()),
            }
            for name, sign in [("switch", -1), ("keep", 1)]:
                eligible = (truth[:, 0] * truth[:, 1] == sign) & m
                answered = eligible & ok.all(1)
                r[name] = dict(
                    n=int(eligible.sum()),
                    answered=int(answered.sum()),
                    both=int(((align > 0).all(1) & answered).sum()),
                )
    return out


def blind(folder, features):
    rows = read(folder / "key.json")["deck"]
    ans = read(folder / "answers.json")
    u = [(k, v) for k, v in zip(rows, ans, strict=True) if k["repeat"] == -1]
    ensure(len(u) == 108, "prior screen")
    q = 23004 + np.array([r["q"] for r, v in u])
    h = np.array([[r["l"], r["r"]] for r, v in u])
    intended = np.array([{"L": 1, "R": -1}.get(v[0], 0) for _, v in u])
    s = decide(np.diff(-sims(features, q, h), axis=1)[:, 0])
    pred = np.where(s.min(1) == s.max(1), s[:, 0], 0)
    return dict(
        n=len(q),
        agree=int((pred * intended > 0).sum()),
        disagree=int((pred * intended < 0).sum()),
        no_direction=int((pred == 0).sum()),
    )


def counts(h, ix):
    c = np.bincount(h[np.arange(len(ix)), ix], minlength=23004)
    opportunity = np.bincount(h.ravel(), minlength=23004)
    use = opportunity >= 10
    return dict(
        unique=int((c > 0).sum()),
        max_used=int(c.max()),
        effective=float(len(ix) ** 2 / (c @ c)),
        most_exposed=int(opportunity.max()),
        over_ten=float(np.max(c[use] / opportunity[use])) if use.any() else None,
    )


def group_ids(idx, q, sel):
    a = idx["products"][q[sel]]
    group = np.column_stack([np.unique(a, return_inverse=True)[1], idx["blocks"][sel]])
    return np.unique(group, axis=0, return_inverse=True)[1]


def compute(folder, idx, q, descriptors, facts, check0, name, descriptors_tail):
    rank = npfile(folder / name / "rank.npz")
    h = rank["top"]
    ensure(h.shape == (len(q), 5) and (h >= 0).all() and (h < 23004).all(), "top")
    ensure((idx["products"][q, None] != idx["products"][h]).all(), "product")
    ensure(
        (np.diff(np.sort(h)) > 0).all() and (np.diff(rank["cos"]) <= 0).all(), "order"
    )
    evidence = sims(descriptors, q, h)
    picks, admissible = safe(evidence)
    # Query-independent and half-history controls never see outcomes either.
    rows = np.arange(len(q))
    rng = np.random.default_rng(21402)
    g = group_ids(idx, q, rows)
    perm = rows.copy()
    for k in np.unique(g):
        seq = rng.permutation(rows[g == k])
        perm[seq] = np.roll(seq, 1)
    mix = safe(sims(descriptors, q[perm], h))[0]
    # Independent control: later half requires new centering and a valid boundary.
    later = safe(sims(descriptors_tail, q, h))[0]
    shift = shifted(descriptors, q, h)
    choices = dict(
        all=picks,
        wrong=mix,
        late=later,
        moved=shift,
        first=np.zeros_like(picks),
        linear=evidence.sum(2).argmax(1),
    )
    for m, k in enumerate(("level", "change", "curvature")):
        choices[k] = evidence[:, :, m].argmax(1)
        choices["without_" + k] = safe(np.delete(evidence, m, axis=2))[0]
    # Only independent evidence has selected alternatives. Now reveal comparison outcomes.
    v = 100 * sims(list(facts.values()), q, h)
    np.testing.assert_allclose(
        v[:, :, 3], 100 * check0[name + "_order"].mean(2), atol=1e-10
    )
    delta = v - v[:, :1]
    any_better = (delta[:, 1:, :3] > 1e-10).all(2)
    oracle = np.where(any_better.any(1), 1 + any_better.argmax(1), 0)
    allout = {}
    for scene, sel in [("all", rows), ("complex", rows[check0["complex"]])]:
        ix = picks[sel]
        hit = ix > 0
        hh = h[sel]
        raw = delta[sel, ix]
        groups = group_ids(idx, q, sel)
        b = np.column_stack([hh[:, 0], hh[np.arange(len(hh)), ix]])
        net = paired_gain(facts, q[sel], b, groups)
        # Expansion of centered gain, averaged over all queries including untouched.
        effects = {
            label + "_" + k: x[:, j]
            for label, x in [("raw", raw), ("net", net)]
            for j, k in enumerate(TASKS)
        }
        st = bands(idx["blocks"][sel], effects)
        choices["privileged"] = oracle
        st.update(
            eligible=int(hit.sum()),
            strict_possible=int(any_better[sel].any(1).sum()),
            certified_candidates=int(admissible[sel].sum()),
            joint_wins=int((raw[:, :3] > 1e-10).all(1).sum()),
            one_worse=int((raw[:, :3] < -1e-10).any(1).sum()),
            all_worse=int((raw[:, :3] < -1e-10).all(1).sum()),
            wins=(raw[:, :3] > 1e-10).sum(0).tolist(),
            losses=(raw[:, :3] < -1e-10).sum(0).tolist(),
            counts=dict(before=counts(hh, np.zeros_like(ix)), after=counts(hh, ix)),
            own_overlap=int((perm[sel] == sel).sum()),
        )
        st["score"] = {}
        for k, p in choices.items():
            d = delta[sel, p[sel]]
            st["score"][k] = dict(
                replaced=int((p[sel] != 0).sum()),
                gain=d.mean(0).tolist(),
                same_changed=int(((p[sel] == ix) & hit).sum()),
            )
        product = idx["products"][q[sel]]
        _, groups, count = np.unique(product, return_inverse=True, return_counts=True)
        st["product_weighted"] = [
            float(np.mean(np.bincount(groups, weights=x) / count)) for x in raw.T
        ]
        st["passed_at_once"] = int(np.sum((raw[:, :3] >= -1e-10).all(1) & hit))
        st["used_sources"] = len(np.unique(product[hit]))
        st["prior"] = v[sel, 0].mean(0).tolist()
        st["evidence_agreement"] = {
            str(j): int(n)
            for j, n in enumerate(
                np.bincount(
                    (evidence[sel, 1:] > evidence[sel, :1] + 1e-12).sum(2).ravel(),
                    minlength=4,
                )
            )
        }
        allout[scene] = st
    return allout


def shifted(features, q, h):
    s = []
    for x in features:
        cols = np.cumsum([512 - h for h in WIDTHS])[:-1] if x.shape[1] > 512 else []
        r = np.column_stack(
            [np.roll(v, v.shape[1] // 2, axis=1) for v in np.split(x, cols, axis=1)]
        )
        out = np.empty(h.shape)
        for i in range(0, len(q), 128):
            a = slice(i, i + 128)
            out[a] = np.einsum("ij,ikj->ik", r[q[a]], x[h[a]])
        s.append(out)
    return safe(np.stack(s, axis=2))[0]


def run(market, folder):
    r = verify()
    w = windows(market)
    pairs = second_panel(w)
    del w
    idx, a, q, ref = panel(market, folder)
    features, truth = observe(a)
    tail = np.array(a[:, :, 1:3])
    tail[:, :256] = tail[:, 256:257]
    recent = both_sides(tail)
    del tail, a
    panels = {}
    for name in METHODS:
        panels[name] = compute(folder, idx, q, features, truth, ref, name, recent)
        print("Checked", name, flush=True)
    return dict(release=r, matched=pairs, blind=blind(folder, features), panels=panels)


if __name__ == "__main__":
    ensure(len(sys.argv) == 4, "market directory, reference archive, new results file")
    save(Path(sys.argv[3]), run(Path(sys.argv[1]), Path(sys.argv[2])))
