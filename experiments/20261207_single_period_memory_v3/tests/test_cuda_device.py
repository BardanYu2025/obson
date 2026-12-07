"""Exercise PyTorch's real CUDA device parsing, replacing only hardware queries and driver calls."""

from types import SimpleNamespace

import pytest
import torch

from src.runtime import device_setup


@pytest.mark.parametrize("ordinal,gib", [(0, 32), (2, 24)])
def test_allocator_uses_the_current_visible_ordinal(monkeypatch, ordinal, gib):
    total = gib * (1 << 30)
    expected = torch.device("cuda", ordinal)
    native_calls = []
    devices = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: ordinal)
    monkeypatch.setattr(torch.cuda.memory, "_lazy_init", lambda: None)
    monkeypatch.setattr(
        torch._C,
        "_cuda_setMemoryFraction",
        lambda fraction, index: native_calls.append((fraction, index)),
        raising=False,
    )

    def properties(device):
        devices.append(device)
        return SimpleNamespace(total_memory=total, name="synthetic GPU")

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "synthetic GPU")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda enabled: None)
    with pytest.raises(ValueError, match="specified index"):
        torch.cuda.set_per_process_memory_fraction(0.5, torch.device("cuda"))
    assert native_calls == []
    assert device_setup() == expected
    assert devices == [expected]
    [(fraction, index)] = native_calls
    assert index == ordinal
    assert fraction == pytest.approx(min(28 / gib, 0.9), abs=1e-10)
