"""Utilidad orientada a objetos para medir tiempos, percentiles y pico de VRAM."""

from collections.abc import Sequence

import torch


class MetricasRendimiento:
    """Gestiona sincronización CUDA, pico de VRAM y resumen estadístico de tiempos."""

    PERCENTILES_INFERENCIA: tuple[int, ...] = (1, 5, 25, 50, 75, 95, 99)

    def __init__(self, dispositivo: str = 'cpu') -> None:
        self.dispositivo = dispositivo

    @property
    def cuda_activo(self) -> bool:
        return self.dispositivo.startswith('cuda') and torch.cuda.is_available()

    def sincronizar(self) -> None:
        """Sincroniza CUDA antes de medir tiempos para evitar distorsiones asíncronas."""
        if self.cuda_activo:
            torch.cuda.synchronize()

    def reiniciar_pico_vram(self) -> None:
        """Reinicia las estadísticas de pico de memoria GPU si CUDA está activo."""
        if self.cuda_activo:
            torch.cuda.reset_peak_memory_stats()

    def obtener_pico_vram_mb(self) -> float | None:
        """Devuelve el pico de VRAM reservada/asignada en MB, o None si no se usa GPU."""
        if not self.cuda_activo:
            return None
        pico_bytes = max(
            torch.cuda.max_memory_allocated(),
            torch.cuda.max_memory_reserved(),
        )
        return round(pico_bytes / (1024 * 1024), 2)

    @staticmethod
    def _percentil_lineal(ordenados: Sequence[float], percentil: float) -> float:
        if len(ordenados) == 1:
            return ordenados[0]
        posicion = (len(ordenados) - 1) * (percentil / 100.0)
        inferior = int(posicion)
        superior = min(inferior + 1, len(ordenados) - 1)
        peso = posicion - inferior
        return ordenados[inferior] * (1.0 - peso) + ordenados[superior] * peso

    @classmethod
    def resumir_tiempos(
        cls,
        tiempos: Sequence[float],
        incluir_percentiles: bool = False,
    ) -> dict[str, float | None]:
        """Calcula min, max, media y opcionalmente percentiles (1, 5, 25, 50, 75, 95, 99)."""
        if not tiempos:
            resumen: dict[str, float | None] = {
                'min': None,
                'max': None,
                'media': None,
            }
            if incluir_percentiles:
                for p in cls.PERCENTILES_INFERENCIA:
                    resumen[f'p{p}'] = None
            return resumen

        ordenados = sorted(float(t) for t in tiempos)
        resumen = {
            'min': round(ordenados[0], 4),
            'max': round(ordenados[-1], 4),
            'media': round(sum(ordenados) / len(ordenados), 4),
        }
        if incluir_percentiles:
            for p in cls.PERCENTILES_INFERENCIA:
                resumen[f'p{p}'] = round(cls._percentil_lineal(ordenados, p), 4)
        return resumen
