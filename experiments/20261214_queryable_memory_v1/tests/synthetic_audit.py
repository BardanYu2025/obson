"""Optional full-size synthetic audit. No market input and no external weights."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from src.diagnostics import isolation
from src.inference import decode, encode, load_encoder, load_price_head
from src.train import (
    create,
    fingerprint,
    recover,
    snapshot,
    update,
    witness,
    witness_batch,
)

from .synthetic import Stub


def audit(arm):
    device = torch.device("cpu")
    net, opt = create(arm, 42, device)
    fp = fingerprint(net)
    sampler = Stub()
    print(arm, fp, isolation(net, sampler, device), flush=True)
    log, _ = update(
        net,
        opt,
        sampler,
        1,
        4,
        {"temperature": [0.005, 0.05], "scales": [2, 1, 1]},
        device,
        True,
    )
    print(log, flush=True)
    assert len(opt.state) == len(list(net.parameters()))
    assert all(sum(x) == 2 * 32 * (16 + 64 + 256 + 512) for x in log["experts"])
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        sample = witness_batch(sampler, device)
        original = witness(net.eval(), sample)
        snapshot(folder, net, opt, {"arm": arm}, 1, "0" * 64)
        torch.save(net.encoder.state_dict(), folder / "encoder.pt")
        torch.save(net.decoder.state_dict(), folder / "price.pt")
        del net, opt
        net, opt = create(arm, 43, device)
        record = recover(folder, net, opt, {"arm": arm}, device)
        assert record["step"] == 1
        for a, b in zip(original, witness(net.eval(), sample), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        del net, opt
        enc = load_encoder(folder / "encoder.pt", device)
        dec = load_price_head(folder / "price.pt", device)
        with torch.no_grad():
            z = enc(sample["x"], sample["time"], sample["period"])
            torch.testing.assert_close(z, original[0], atol=0, rtol=0)
        state = encode(enc, sampler.m, [(0, 0)], device)
        restored = decode(dec, state, sample["anchor"].numpy()[:1], device)
        assert restored.shape == (1, 512, 4)
        assert state.nbytes == 16384
        print("Restored full and standalone", arm, flush=True)
    return fp


if __name__ == "__main__":
    torch.set_num_threads(4)
    a = audit("moe")
    b = audit("dense")
    assert a["common"] == b["common"]
    assert a["parameters"] - b["parameters"] == 1576960
