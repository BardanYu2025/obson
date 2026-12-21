import os
import platform
import numpy as np
import torch
from .identity import CFG, release, revision

GIB = 2**30
WORKNAME = "babel-price-relation-gpu-v4"


def device_setup():
    if (np.__version__, torch.__version__.split("+")[0], torch.version.cuda) != (
        "2.3.3",
        "2.8.0",
        "12.8",
    ):
        raise RuntimeError("Use numpy 2.3.3 and torch 2.8.0+cu128")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Use scripts/autodl.sh")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    free, total = torch.cuda.mem_get_info(device)
    cap = min(0.85 * total, CFG["cap_gib"] * GIB)
    torch.cuda.set_per_process_memory_fraction(float(cap / total), device)
    print(
        f"CUDA {torch.cuda.get_device_name(device)} free={free / GIB:.2f} GiB, allocator cap={cap / GIB:.2f} GiB",
        flush=True,
    )
    return device


def source(device):
    return dict(
        release=release(),
        commit=revision(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name(device),
        capability=list(torch.cuda.get_device_capability(device)),
    )


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
