import os
import platform
import time

import numpy as np
import torch

from .identity import release, revision

GIB = 2**30


def setup(replay=False):
    if (np.__version__, torch.__version__.split("+")[0], torch.version.cuda) != (
        "2.3.3",
        "2.8.0",
        "12.8",
    ) or not torch.cuda.is_available():
        raise RuntimeError("Requires numpy 2.3.3 and CUDA torch 2.8.0+cu128")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Use scripts/autodl.sh")
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    free, total = torch.cuda.mem_get_info(dev)
    cap = min(64 * GIB, int(total * 0.90))
    if free < (6 if replay else 22) * GIB or cap < 21 * GIB:
        raise RuntimeError("Need at least 22 GiB free; suggested card 24 GiB or larger")
    torch.cuda.set_per_process_memory_fraction(cap / total, dev)
    ident = dict(
        gpu=torch.cuda.get_device_name(dev),
        capability=list(torch.cuda.get_device_capability(dev)),
        total=total,
        cap=cap,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        numpy=np.__version__,
        release=release(),
        commit=revision(),
    )
    print(
        f"CUDA {ident['gpu']} free {free / GIB:.2f} GiB, allocator cap {cap / GIB:.2f} GiB",
        flush=True,
    )
    return dev, ident


def clock(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.monotonic()
