"""Device choice for the neural models: cuda, else mps, else cpu (OBSERVER_DEVICE / config overrides).
fp32 everywhere (masterplan 3.5)."""
from __future__ import annotations

import platform


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def pick_device(setting: str = "auto") -> str:
    if setting and setting != "auto":
        return setting
    torch = _torch()
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_label(device: str) -> str:
    """A label for reports, e.g. 'cuda: NVIDIA A10', 'mps: Apple GPU', 'cpu: x86_64'."""
    torch = _torch()
    if device.startswith("cuda") and torch is not None and torch.cuda.is_available():
        return f"cuda: {torch.cuda.get_device_name(0)}"
    if device == "mps":
        return "mps: Apple GPU"
    return f"cpu: {platform.machine() or 'unknown'}"
