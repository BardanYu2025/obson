"""One full normal-equation solve per update. No fit on future/held products."""

import gc
import sys
import torch
from pathlib import Path
from .identity import atomic, check, stamp, save, read, CFG, digest
from .frozen import fingerprint
from .writer import Axis, assignment, standardize, train_step, targets
from .data import quotes
from .runtime import clock


def store(p, obj):
    with atomic(p) as t:
        with t.open("wb") as f:
            torch.save(obj, f)


def snapshot(folder, epoch, layer):
    file = folder / f"axis-{epoch}.pt"
    store(file, layer.state_dict())
    save(file.with_suffix(".json"), stamp(file))


def read_snapshot(file):
    check(file, read(file.with_suffix(".json")))
    return load(file)


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def prepare(w, records, device):
    y, _, raw = quotes(w)
    del w
    truth = targets(y, CFG["training_spans"]).to(device)
    truth -= truth.mean(0)
    raw = torch.nn.functional.pad(raw, (0, records.shape[1] - 3 - raw.size(1)))
    return torch.from_numpy(records[:, 3:]).to(device), raw.to(device), truth


def initial(x, y, seed, arm):
    layer = Axis(x.size(1), seed).to(x.device)
    layer.initialize()
    opt = torch.optim.Adam(layer.parameters(), lr=CFG["lr"], foreach=False)
    norm = standardize(x)
    ids = assignment(len(x), seed, arm)
    context = dict(
        init=fingerprint(layer),
        norm=fingerprint(norm),
        rows=fingerprint(x),
        labels=fingerprint(y),
        order=fingerprint(ids),
    )
    return (
        layer,
        opt,
        (x.double() - norm[0]) / norm[1],
        y.index_select(0, ids.to(x.device)),
        norm,
        context,
    )


def restart(folder, identity, layer, opt):
    pointer = folder / "latest.json"
    if not pointer.exists():
        return []
    meta = read(pointer)
    assert meta["identity"] == identity and meta["file"] == f"step-{meta['epoch']}.pt"
    f = folder / meta["file"]
    check(f, meta)
    state = load(f)
    assert state["identity"] == identity
    layer.load_state_dict(state["layer"])
    opt.load_state_dict(state["optimizer"])
    assert (
        fingerprint(layer) == meta["weights"]
        and fingerprint(opt.state_dict()) == meta["adam"]
    )
    h = state["history"]
    assert [s["epoch"] for s in h] == list(range(1, meta["epoch"] + 1))
    print("Restored", folder.name, meta["epoch"], flush=True)
    return h


def checkpoint(folder, identity, layer, opt, norm, history):
    epoch = len(history)
    p = folder / f"step-{epoch}.pt"
    store(
        p,
        dict(
            layer=layer.state_dict(),
            optimizer=opt.state_dict(),
            identity=identity,
            norm=norm,
            history=history,
        ),
    )
    save(
        folder / "latest.json",
        dict(
            identity=identity,
            file=p.name,
            epoch=epoch,
            weights=fingerprint(layer),
            adam=fingerprint(opt.state_dict()),
            **stamp(p),
        ),
    )
    for previous in folder.glob("step-*.pt"):
        if previous != p:
            previous.unlink()


def exported(folder, dev):
    p = folder / "latest.json"
    m = read(p)
    f = folder / m["file"]
    check(f, m)
    s = load(f)
    assert s["identity"] == m["identity"] and fingerprint(s["layer"]) == m["weights"]
    return s, params(s["layer"], s["norm"], dev)


@torch.no_grad()
def params(state, norm, dev):
    lay = Axis(len(norm[0]), 0)
    lay.load_state_dict(state)
    return (*(v.to(dev) for v in norm), lay.to(dev).matrices())


def fit(folder, plan_hash, x, y, seed, arm, pilot=False):
    layer, opt, z, t, norm, meta = initial(x, y, seed, arm)
    identity = digest([plan_hash, seed, arm, meta])
    h = restart(folder, identity, layer, opt)
    limit = 2 if pilot else CFG["epochs"]
    if not h:
        snapshot(folder, 0, layer)
    assert len(h) <= limit
    for epoch in range(len(h) + 1, limit + 1):
        start = clock(x.device)
        row = train_step(layer, opt, z, t, epoch, arm)
        row["seconds"] = clock(x.device) - start
        h.append(row)
        if epoch in CFG["curve"]:
            snapshot(folder, epoch, layer)
        if epoch % CFG["every"] == 0 or epoch == limit:
            checkpoint(folder, identity, layer, opt, norm, h)
        if epoch == 1 or epoch % 4 == 0 or pilot:
            print(seed, arm, epoch, "/", limit, row, flush=True)
    assert (fingerprint(layer) == meta["init"]) == (arm == "fixed")
    result = dict(
        identity=identity, **meta, latest=read(folder / "latest.json"), history=h
    )
    if pilot:
        item = train_step(layer, opt, z, t, 3, arm)
        result["next"] = dict(
            weights=fingerprint(layer),
            adam=fingerprint(opt.state_dict()),
            loss=item["loss"],
        )
    save(folder / "training.json", result)
    return result


def fair(reports):
    assert set(reports) == set(CFG["write"])
    for key in ("labels", "init"):
        assert len({v[key] for v in reports.values()}) == 1
    for key in ("norm", "rows"):
        assert len({reports[k][key] for k in ("fixed", "shuffled", "trained")}) == 1
    assert (
        reports["trained"]["order"]
        == reports["fixed"]["order"]
        == reports["raw_trained"]["order"]
        != reports["shuffled"]["order"]
    )
    assert all(v["latest"]["epoch"] == CFG["epochs"] for v in reports.values())


def clean():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def replay(path):
    """New interpreter on a disposable preflight step or on the formal final file."""
    from .runtime import setup
    from .verify import INPUT, inputs, contents
    from .data import Panel
    from .identity import offline_ticks
    from .frozen import restore
    from .prices import round_trip
    from .writer import reconstructed
    import numpy as np

    dev, ident = setup()
    proof = read(path / "replay.json")
    assert proof["ident"] == ident
    arm = proof["parent"]
    inputs()
    panel = Panel(INPUT, offline_ticks())
    model, _, _ = restore(arm, contents(arm), panel.get("witness").price, dev)
    saved = load(path / "proof.pt")
    state, p = exported(path, dev)
    assert fingerprint(state["optimizer"]) == proof["adam"]
    before = saved["before"].numpy()
    price, err, record = round_trip(model, before, p)
    np.testing.assert_array_equal(saved["record"].numpy(), record)
    np.testing.assert_array_equal(saved["price"].numpy(), price)
    np.testing.assert_array_equal(
        reconstructed(saved["record"].numpy(), model, p), price
    )
    if "next" in proof:
        f = path.parent / "write.npy"
        check(f, proof["write"])
        x, _, y = prepare(panel.get("write"), np.load(f, allow_pickle=False), dev)
        layer, opt, z, t, _, _ = initial(x, y, int(arm[:3]), "trained")
        h = restart(path, state["identity"], layer, opt)
        item = train_step(layer, opt, z, t, len(h) + 1, "trained")
        assert proof["next"] == dict(
            weights=fingerprint(layer),
            adam=fingerprint(opt.state_dict()),
            loss=item["loss"],
        )
    print(
        "Clean restore passed",
        arm,
        "inverse relative",
        err,
        "next update" if "next" in proof else "final",
        flush=True,
    )


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
