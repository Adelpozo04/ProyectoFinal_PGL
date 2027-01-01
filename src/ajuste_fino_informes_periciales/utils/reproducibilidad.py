"""Control de la aleatoriedad del entrenamiento y la inferencia."""

import os
import random

import numpy as np
import torch


def activar_determinismo() -> None:
    """Pide a PyTorch operaciones deterministas. Debe llamarse antes de usar CUDA.

    Las operaciones sin versión determinista solo emiten un aviso, para no impedir la
    ejecución en GPU.
    """

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def fijar_semilla(semilla: int) -> None:
    """Reinicia los generadores aleatorios de Python, NumPy y PyTorch (CPU y GPU)."""

    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
