"""CUDA setup and atomic price evidence using the parent numerical settings."""

import hashlib
import numpy as np
import torch
from .common import ROOT, atomic, read_json
from .model import Embedding
from .training import make_optimizer

CFG = read_json(ROOT / "configs/design.json")
GIB = 1024**3


def panel_fingerprint(values):
    h = hashlib.sha256()
    for key in CFG["panel_keys"]:
        a = np.ascontiguousarray(values[key])
        h.update(key.encode())
        h.update(a.dtype.str.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError("The training entrypoint requires AutoDL CUDA.")
    import pyarrow

    versions = (
        torch.__version__.split("+")[0],
        np.__version__,
        pyarrow.__version__,
        torch.version.cuda,
    )
    if versions != ("2.8.0", "2.3.3", "26.0.1", "12.8"):
        raise RuntimeError(f"Unexpected environment {versions}. See requirements.lock.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    # The interval bias needs gradients. Use the deterministic SDPA math kernel on all CUDA cards.
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    free, total = torch.cuda.mem_get_info()
    budget = min(CFG["memory_limit_gib"] * GIB, total) * CFG["memory_fraction"]
    torch.cuda.set_per_process_memory_fraction(budget / total)
    print(
        f"CUDA {torch.cuda.get_device_name()}; total {total / GIB:.1f} GiB; allocator cap {budget / GIB:.1f} GiB; free {free / GIB:.1f} GiB",
        flush=True,
    )
    return torch.device("cuda")


def network(arm, seed, stats, device):
    model = Embedding(arm, stats, seed).to(device)
    return model, make_optimizer(model)


def configure_writer(model, opt, variant, seed):
    if variant not in CFG["variants"]:
        raise ValueError(f"Unknown variant: {variant}")
    if variant in ("memory", "combined"):
        model.add_minute_writer(CFG["writer_hidden"], seed)
        for ndim_multiple, decay in ((True, 0.01), (False, 0.0)):
            params = [
                p
                for p in model.minute_writer.parameters()
                if (p.ndim >= 2) == ndim_multiple
            ]
            opt.add_param_group(
                {"params": params, "weight_decay": decay, "lr": CFG["continuation_lr"]}
            )


def child_network(meta, stats, device):
    model, opt = network("moe", meta["seed"], stats, device)
    configure_writer(model, opt, meta["variant"], meta["seed"])
    return model, opt


def save_prices(path, data):
    with atomic(path) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
