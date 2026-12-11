"""Observe the parent's unmodified forward pass, including its terminal LayerNorm."""

from contextlib import contextmanager

import numpy as np
import torch

from .market import CONFIG, LO, HI, returns
from .prices import price_inputs, quotes
from .scoring import turns


@contextmanager
def observe(net):
    buffers = {}

    def local_hook(module, args, output):
        buffers["local"] = output[:, LO:HI].detach().float().contiguous()

    def last_hook(module, args, output):
        buffers["last"] = output.detach().float()

    handles = (
        net.encoder.blocks[-1].register_forward_hook(local_hook),
        net.encoder.norm.register_forward_hook(last_hook),
    )
    try:
        yield buffers
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def extract(
    net, market, addresses, split, device, reference=None, anchors=None, batch_size=2
):
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("The parent must be completely frozen")
    width = net.encoder.final.in_features
    n = len(addresses)
    output = {
        name: torch.empty(shape, device=device, dtype=torch.float32)
        for name, shape in (
            ("local", (n, HI - LO, width)),
            ("last", (n, width)),
            ("z", (n, net.encoder.final.out_features)),
        )
    }
    replay_error = 0.0
    with observe(net) as buffers:
        for i in range(0, n, batch_size):
            chunk = addresses[i : i + batch_size]
            rows = np.stack([market.get(a, split) for a in chunk])
            x = price_inputs(
                rows["value"][..., :4], rows["time"], np.ones(len(chunk), dtype=int)
            )
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                z = net.encoder(torch.as_tensor(x, device=device))
                if reference is not None:
                    price = (
                        quotes(
                            net.decode(z),
                            torch.as_tensor(anchors[i : i + len(chunk)], device=device),
                        )
                        .cpu()
                        .numpy()
                    )
                    expected = reference[i : i + len(chunk)]
                    np.testing.assert_allclose(
                        price,
                        expected,
                        rtol=CONFIG["replay_rtol"],
                        atol=CONFIG["replay_atol"],
                        err_msg="Historical decoder replay failed",
                    )
                    np.testing.assert_array_equal(
                        turns(returns(price[:, LO:HI]))[0],
                        turns(returns(expected[:, LO:HI]))[0],
                        err_msg="Minute-center replay failed",
                    )
                    replay_error = max(
                        replay_error, float(np.max(np.abs(price / expected - 1) * 1e4))
                    )
            if i == 0:
                torch.testing.assert_close(
                    net.encoder.final(buffers["last"]), z, rtol=0, atol=0
                )
            for name, value in (
                ("local", buffers["local"]),
                ("last", buffers["last"]),
                ("z", z),
            ):
                output[name][i : i + len(chunk)] = value
            if n >= 1024 and (i + len(chunk)) % 512 == 0:
                print(f"  frozen forward {i + len(chunk)}/{n}", flush=True)
    if not all(t.isfinite().all().item() for t in output.values()):
        raise ValueError("Nonfinite parent representation")
    return output, replay_error
