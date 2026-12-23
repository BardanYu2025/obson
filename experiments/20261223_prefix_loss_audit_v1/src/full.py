"""Production-shape artificial vector-Jacobian measurements, never optimize."""

import torch
from .net import components, mass, factors, Model
from .identity import verify, emit
from .screen import make, scale, ARMS, SEEDS


def main():
    rev = verify()
    torch.set_num_threads(3)
    n = 512
    panel = make(128, n, 82001)
    u, R = scale(panel)
    p = panel[3:4]
    x, q, a = factors(p, u)
    report = {}
    for s in SEEDS:
        torch.manual_seed(s)
        m = Model()
        enc = list(m.encoder.parameters())
        g = {key: [torch.zeros_like(t) for t in enc] for key in ARMS}
        age = {key: torch.zeros(n, 2, dtype=torch.float64) for key in ARMS}
        w = {key: mass(n, key in ("F", "C")) for key in ARMS}
        last = {}
        for lo in range(0, n, 8):
            z = m.encoder(x[:, : lo + 8], a, lo)
            out = m.decoder(z[0], True)
            for key in ARMS:
                val, _ = components(
                    out, z, q, a, lo, n, u, w[key], R if key in ("T", "C") else None
                )
                grads = torch.autograd.grad(
                    val, enc + list(out[2:]), retain_graph=key != ARMS[-1]
                )
                with torch.no_grad():
                    for j, t in enumerate(grads[:-2]):
                        g[key][j].add_(t)
                    for j, t in enumerate(grads[-2:]):
                        age[key][:, j] += t.double().abs().sum((0, 2))
                    if lo == n - 8:
                        v = sum(t[-1].double().abs().sum(1) for t in grads[-2:])
                        last[key] = float(v[-8:].sum() / v[-64:].sum())
            del out, z, grads
        flat = {k: torch.cat([v.flatten() for v in g[k]]) for k in ARMS}
        report[s] = {}
        for k in ARMS:
            cut = age[k]
            assert torch.isfinite(flat[k]).all() and float(flat[k].norm()) > 0
            report[s][k] = dict(
                norm=float(flat[k].norm()),
                cosine_B=float(
                    torch.nn.functional.cosine_similarity(flat[k], flat["B"], dim=0)
                ),
                old_output_L1=float(cut[-64:].sum()),
                old_backup=float(cut[-64:, 1].sum()),
                old_share=float(cut[-64:].sum() / cut.sum()),
                recent_share=float(cut[:64].sum() / cut.sum()),
                first_8_in_last_old=last[k],
            )
        print(s, report[s], flush=True)
    emit("full.json", dict(commit=rev, unit=u, R=R, results=report))


if __name__ == "__main__":
    main()
