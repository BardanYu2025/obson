"""Only attested synthetic inputs. Produce every query and candidate feature before pairing."""

import json
import sys
from pathlib import Path

import torch
from bridge import Bridge, generate, load, project, restore, split
from checks import ROOT, ensure, seal, sha
from geometry import EVAL
from order import arms, crossed, describe, fact, grade
from pairs import prompts


def read_models(folder, previous, seed):
    hashes = json.loads((ROOT / "configs/old.json").read_text())[str(seed)]
    maps = {
        "native": None,
        "fixed": restore(load(folder, seed, "fixed")),
        "ordered": restore(load(folder, seed, "ordered")),
    }
    for name, key in hashes.items():
        path = previous / str(seed) / (name + ".pt")
        ensure(sha(path) == key, "unknown synthetic writer")
        maps[name] = restore(torch.load(path, weights_only=True, map_location="cpu"))
    return maps


def record_all(bridge, models, q):
    _, content, raw = split(bridge.encode(q))
    return {
        name: project(raw if name == "raw_joint" else content, params).double()
        for name, params in models.items()
    }


def directions(bridge, models, q, n, base):
    # No labels or pairing information in this function. Candidates are stored once.
    h = len(q) // 2
    parts = {k: [] for k in models}
    for t in q[h:].split(256):
        views = prompts(t, n, True)[:, 1:]
        z = record_all(bridge, models, views)
        for k, v in z.items():
            parts[k].append(v)
    result = {}
    for k, values in parts.items():
        v = base[k]
        a = v[h:]
        b, c, d = torch.cat(values).unbind(1)
        s = (a - b - c + d) / 4
        small = s.norm(dim=-1) < 1e-6 * torch.stack(
            [z.norm(dim=-1) for z in [a, b, c, d]]
        ).mean(0)
        s[small] = 0
        # Only late rows can be queried. Invalid accesses surface as nonfinite values.
        result[k] = (
            torch.cat([torch.full_like(s, float("nan")), s]).numpy(),
            v.numpy(),
        )
    return result


@torch.no_grad()
def main(seed, folder, previous):
    release = seal()
    ensure(seed in (1811, 1812), "seed")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    parent = Bridge(folder, seed)
    models = read_models(folder, previous, seed)
    output = {"release": release, "seed": seed}
    for j, regime in enumerate(["walk", "shock"]):
        offset = 7330000 + 1000 * (seed - 1811) + 10 * j
        q = generate(8192, offset, j == 1)
        base = record_all(parent, models, q)
        print(seed, regime, "encoded", flush=True)
        grouped = []
        for n in EVAL:
            v, code = arms(q.numpy().astype(float), n)
            v["records"] = directions(parent, models, q, n, base)
            y = fact(q.numpy(), n)
            ids = crossed(code, y, offset + n)
            stats = grade(v, y, ids)
            print(seed, regime, n, stats["n"], flush=True)
            grouped.append(stats)
        res = describe(grouped)
        ok = False
        if res["support"]:
            score = res["scores"]
            m = score["joint"]
            ok = (
                m["single"] >= 0.55
                and m["min_span"] > 0.5
                and m["both"] > 0.25
                and all(
                    m["single"] - score[key]["single"] >= 0.02
                    for key in [
                        "plain",
                        "mismatch",
                        "fixed",
                        "native",
                        "ramp",
                        "raw_joint",
                    ]
                )
            )
        output[regime] = dict(by_span=grouped, summary=res, qualified=bool(ok))
    with (ROOT / "runs" / f"artificial-{seed}.json").open("x") as f:
        json.dump(output, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
