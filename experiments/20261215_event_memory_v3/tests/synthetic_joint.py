"""Extra CPU-only end-to-end fit, with synthetic rows."""

import torch
from src.common import DESIGN as D
from src.events import event_terms
from src.loss import losses
from src.train import calibration, create, fingerprint, update, windows

from .synthetic import Stub


def main():
    torch.set_num_threads(5)
    cpu = torch.device("cpu")
    st = Stub()
    D["balance_steps"] = 1
    cal = calibration(st, cpu)
    print("toy cal", cal, flush=True)
    for arm in D["arms"]:
        net, opt = create(arm, 42, cpu)
        print(arm, fingerprint(net), flush=True)
        res, _ = update(net, opt, st, 1, 4, cal, cpu, True)
        print(arm, "joint", res, flush=True)
        del net, opt
        net, opt = create(arm, 42, cpu)
        x, _ = windows(st.m, [(i, 0) for i in (1, 6, 13, 15)], cpu)
        coeff = torch.tensor(D["outer"]) / torch.tensor(cal["scales"])
        coeff[1] = D["outer"][1] / cal["middle_scales"][arm]
        for i in range(33):
            opt.zero_grad(set_to_none=True)
            z = net.encoder(x)
            terms, pair = losses(net, z, x, [4], return_prices=True)
            if i % 8 == 0:
                sub = (
                    event_terms(net.events, z, x, [4]).tolist()
                    if arm == "event"
                    else []
                )
                print(
                    arm,
                    i,
                    terms.tolist(),
                    sub,
                    "single/full",
                    torch.stack(pair).detach().tolist(),
                    flush=True,
                )
            if i == 32:
                break
            (terms * coeff).sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        del net, opt


if __name__ == "__main__":
    main()
