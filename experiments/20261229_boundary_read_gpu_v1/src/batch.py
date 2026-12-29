"""Per-fit transactions. Only sealed full-panel predictions enter the decision."""

import csv

import numpy as np

from .data import reader_panels
from .evaluate import breakdown, learning, linear, match_prior, solve
from .frozen import fingerprint
from .identity import CFG, ROOT, atomic, check, digest, read, save, stamp
from .questions import NAMES
from .train import HEADS, attest, fit, initial, store


def panels(w):
    small, proof = reader_panels(w)
    assert proof == read(ROOT / "configs/read_panels.json")
    result = {"full": np.arange(len(w))}
    for k, sizes in small.items():
        a, b = sizes.values()
        assert np.array_equal(a, b[: len(a)])
        for n, ids in sizes.items():
            assert len(ids) == len(set(ids.tolist())) == int(n)
            result[k + "-" + n] = ids
    return result


def bundle(p, **fields):
    with atomic(p) as t:
        with t.open("wb") as f:
            np.savez_compressed(f, **fields)


def bind(job, indices, y, seed, plan, name):
    return dict(
        job=job,
        plan=plan,
        representation=name,
        seed=seed,
        init=fingerprint(initial(4093, seed)),
        indices=digest(indices.tolist()),
        targets=fingerprint(y),
        steps=CFG["epochs"],
    )


def certified(path, identity):
    receipt = read(path / "done.json")
    if receipt["identity"] != identity:
        raise ValueError("different job")
    expected = {"state.pt", "result.json"}
    if identity["job"] == "full":
        expected.update(["scores.npz", "rows.npz"])
    assert set(receipt["files"]) == expected
    for name, ref in receipt["files"].items():
        check(path / name, ref)
    row = read(path / "result.json")
    assert row["identity"] == identity
    return row


def run_fit(
    path, identity, x, y, parts, test, fit_board, dev_board, groups, prior=None
):
    if (path / "done.json").exists():
        return certified(path, identity)
    full = identity["job"] == "full"
    state, snaps = fit(x, y, identity["seed"])
    assert state["init"] == identity["init"] and state["steps"] == identity["steps"]
    state["identity"] = identity
    state["linear"], info = solve(x, y, parts)
    # All parameters, including the linear diagnostics, are fixed before scoring.
    attest(state, x, y, x.device)
    store(path / "state.pt", state)
    curves, last = learning(snaps, state, x, test, fit_board, dev_board, groups)
    result = dict(
        identity=identity, size=len(x), solver=info, trace=state["trace"], curves=curves
    )
    for k, s in linear(state["linear"], test).items():
        last[k] = dev_board.stats(s), s
    if prior is not None:
        result["replication"] = match_prior(last["ridge"][0], prior)
    files = ["state.pt", "result.json"]
    result["end"] = {
        k: breakdown(r, groups if full else {i: groups[i] for i in ("seen", "held")})
        for k, (r, _) in last.items()
    }
    if full:
        bundle(path / "scores.npz", **{k: z for k, (_, z) in last.items()})
        bundle(path / "rows.npz", **{k: r for k, (r, _) in last.items()})
        files += ["scores.npz", "rows.npz"]
    save(path / "result.json", result)
    save(
        path / "done.json",
        dict(identity=identity, files={k: stamp(path / k) for k in files}),
    )
    return certified(path, identity)


def fairness(results):
    assert set(results) == set(CFG["representations"])
    reference = {}
    for nm, batch in results.items():
        assert len(batch) == 7
        for r in batch:
            a = dict(r["identity"])
            assert a.pop("representation") == nm
            job = a["job"]
            assert a == reference.setdefault(job, a)
            assert sorted(map(int, r["curves"])) == CFG["curve"]
            assert all(set(pair) == set(HEADS) for pair in r["curves"].values())
        assert len({r["identity"]["job"] for r in batch}) == 7
    assert len(reference) == 7
    return reference


def write_csv(p, results):
    with atomic(p) as t, t.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "representation",
                "panel",
                "size",
                "step",
                "head",
                "subset",
                "split_bce",
                *NAMES,
                "pre_gradient_0",
                "pre_gradient_1",
                "rare_branch_questions",
            ]
        )
        for name, batch in results.items():
            for r in batch:
                for step in CFG["curve"]:
                    for head in HEADS:
                        row = r["curves"][str(step)][head]
                        g = r["trace"][str(step)][head]
                        for split in ("fit", "dev", "seen", "held"):
                            side = row["fit" if split == "fit" else "dev"]
                            v = side[split if split in ("seen", "held") else "summary"]
                            out.writerow(
                                [
                                    name,
                                    r["identity"]["job"],
                                    r["size"],
                                    step,
                                    head,
                                    split,
                                    side["bce"]
                                    if split in ("fit", "dev")
                                    else v["bce"],
                                    *[v[k] for k in NAMES],
                                    *g["gradient_norms"],
                                    g["rare_branch_questions"],
                                ]
                            )
