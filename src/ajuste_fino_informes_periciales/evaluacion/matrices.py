"""Visualización de matrices de confusión por dimensión."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
from .metricas import Metricas


class MatricesConfusion:
    """Muestra una matriz de confusión por dimensión y configuración de modelo."""

    def __init__(self, metricas: Metricas) -> None:
        self.metricas = metricas

    def mostrar(self, modelos: list[dict]) -> None:
        """Dibuja una figura con todos los modelos para cada dimensión."""


        for dimension_id in self.metricas.ids_dimensiones:
            if not self.metricas.filas_evaluables(
                modelos[0]['resultados'], dimension_id
            ):
                continue
            etiquetas = self.metricas.etiquetas_matriz(dimension_id)
            columnas = min(2, len(modelos))
            filas = (len(modelos) + columnas - 1) // columnas
            figura, ejes = plt.subplots(
                filas,
                columnas,
                figsize=(7 * columnas, 5 * filas),
                squeeze=False,
            )

            for modelo, eje in zip(modelos, ejes.flat):
                display = ConfusionMatrixDisplay(
                    confusion_matrix=np.asarray(
                        self.metricas.matriz_confusion(
                            modelo['resultados'], dimension_id
                        )
                    ),
                    display_labels=etiquetas,
                )
                display.plot(
                    ax=eje,
                    cmap='Blues',
                    colorbar=False,
                    values_format='d',
                    xticks_rotation=45,
                )
                eje.set_title(
                    f"{modelo['nombre_completo']}\n({modelo['abreviatura']})"
                )

            for eje in list(ejes.flat)[len(modelos):]:
                figura.delaxes(eje)

            figura.suptitle(
                f'Dimensión {dimension_id}: matrices de confusión '
                '(filas = esperada; columnas = predicha). '
                f"'{self.metricas.PREDICCION_INVALIDA}' solo puede aparecer "
                'como predicción.'
            )
            figura.tight_layout(rect=(0, 0, 1, 0.94))
            plt.show()
