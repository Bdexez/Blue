"""Disponibilité de Triton pour les noyaux CUDA de Blue."""

from functools import lru_cache

import torch

try:
    import triton
except ImportError:  # PyTorch sans Triton (CPU, certaines plateformes) : implémentations PyTorch.
    triton = None


@lru_cache(maxsize=None)
def _capable(index: int) -> bool:
    # Triton ne génère pas de code pour les GPU antérieurs à Volta (capacité 7.0).
    return torch.cuda.get_device_capability(index) >= (7, 0)


def triton_device(x: torch.Tensor) -> bool:
    """Le tenseur est sur un GPU que les noyaux Triton savent cibler."""
    return triton is not None and x.is_cuda and _capable(x.device.index if x.device.index is not None
                                                          else torch.cuda.current_device())
