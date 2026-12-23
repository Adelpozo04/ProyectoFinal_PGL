from ..dimensiones.conclusiones_data import CONCLUSION_VALUES
from .metricas import PREDICCION_INVALIDA, matriz_confusion


def mostrar_matrices_confusion(modelos: list[dict]) -> None:
    """Metodo para sacar todas la matrices de confusion de los modelos almacenados en la clase"""
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay

    #Establecemos las etiquetas usadas como indices para las matrices de confusion
    etiquetas = [*sorted(CONCLUSION_VALUES), PREDICCION_INVALIDA]

    #Establecemos el tamanyo de filas y columnas que tendran las matrices de confusion para la generacion de la figura
    columnas = min(2, len(modelos))
    filas = (len(modelos) + columnas - 1) // columnas
    figura, ejes = plt.subplots(
        filas,
        columnas,
        figsize=(7 * columnas, 5 * filas),
        squeeze=False,
    )

    # Para cada modelo se calcula y representa su matriz esperado/predicho.
    for modelo, eje in zip(modelos, ejes.flat):
        #Establecemos el formato de como se va a ver la matriz de confusion
        display = ConfusionMatrixDisplay(
            confusion_matrix=np.asarray(
                matriz_confusion(modelo['resultados'], etiquetas)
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
        eje.set_title(f"{modelo['nombre_completo']}\n({modelo['abreviatura']})")

    for eje in list(ejes.flat)[len(modelos):]:
        figura.delaxes(eje)

    figura.suptitle(
        "Matrices de confusión (filas = esperada; columnas = predicha). "
        f"'{PREDICCION_INVALIDA}' solo puede aparecer como predicción."
    )
    figura.tight_layout(rect=(0, 0, 1, 0.94))
    plt.show()
