"""Disponibilité de Triton pour les noyaux CUDA de Blue."""

import os
import warnings

import torch

# Triton 3.10 désactivera par défaut la contraction FMA (« FP fusion ») et Triton 3.9 avertit à chaque
# processus. Fixer explicitement la valeur actuelle garde les mêmes résultats numériques pour nos noyaux
# d'une version à l'autre (une valeur choisie par l'utilisateur est respectée).
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

try:
    import triton
    import triton.language as tl
except ImportError:  # PyTorch sans Triton (CPU, certaines plateformes) : implémentations PyTorch.
    triton = None

if triton is not None:

    @triton.jit
    def _probe_kernel(x_ptr, n, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        mask = offsets < n
        tl.store(x_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) + 1.0, mask=mask)


_CAPABLE = {}


def _capable(index: int) -> bool:
    if index in _CAPABLE:
        return _CAPABLE[index]
    if torch.cuda.is_current_stream_capturing():
        return False  # Pas de sonde (synchronisante) pendant une capture de CUDA graph ; état non mémorisé.
    _CAPABLE[index] = _probe(index)
    return _CAPABLE[index]


def _probe(index: int) -> bool:
    # Triton ne génère pas de code pour les GPU antérieurs à Volta (capacité 7.0).
    if torch.cuda.get_device_capability(index) < (7, 0):
        return False
    # Compiler et exécuter une fois un noyau trivial : sans compilateur C ou avec une installation
    # incomplète, Triton échoue au premier lancement ; mieux vaut alors les implémentations PyTorch.
    try:
        with torch.cuda.device(index):
            probe = torch.zeros(4, device=f"cuda:{index}")
            _probe_kernel[(1,)](probe, 4, BLOCK=4)
            if probe.tolist() != [1.0] * 4:
                raise RuntimeError("résultat inattendu du noyau de test")
    except Exception as exc:  # noqa: BLE001 - toute défaillance de Triton désactive ses noyaux.
        warnings.warn(f"Noyaux Triton désactivés, implémentations PyTorch utilisées : {exc}", RuntimeWarning)
        return False
    return True


def triton_device(x: torch.Tensor) -> bool:
    """Le tenseur est sur un GPU que les noyaux Triton savent cibler."""
    return triton is not None and x.is_cuda and _capable(x.device.index if x.device.index is not None
                                                          else torch.cuda.current_device())
