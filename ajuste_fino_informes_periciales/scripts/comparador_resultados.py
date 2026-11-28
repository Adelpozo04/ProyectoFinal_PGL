from scripts.cargador_informes import CargadorInformes


class ComparadorResultados:
    """Resume y compara los resultados de varias configuraciones de modelo."""

    PREDICCION_INVALIDA = 'sin JSON válido'

    def __init__(self, modelos: list[dict]):
        if not modelos:
            raise ValueError('Debe proporcionarse al menos un modelo.')

        abreviaturas = set()
        referencia_casos = None
        for modelo in modelos:
            if not isinstance(modelo, dict) or not {
                'nombre_completo',
                'abreviatura',
                'resultados',
            }.issubset(modelo):
                raise ValueError(
                    'Cada modelo debe incluir nombre_completo, abreviatura y resultados.'
                )
            if (
                not isinstance(modelo['nombre_completo'], str)
                or not modelo['nombre_completo'].strip()
            ):
                raise ValueError('El nombre completo de cada modelo debe ser texto no vacío.')
            abreviatura = modelo['abreviatura']
            if not isinstance(abreviatura, str) or not abreviatura.strip():
                raise ValueError('La abreviatura de cada modelo debe ser texto no vacío.')
            if abreviatura in abreviaturas:
                raise ValueError(f'Abreviatura de modelo duplicada: {abreviatura!r}.')
            abreviaturas.add(abreviatura)
            resultados = modelo['resultados']
            if not isinstance(resultados, list):
                raise TypeError(f'Los resultados de {abreviatura!r} deben ser una lista.')

            casos = [(fila['id'], fila['esperada']) for fila in resultados]
            if any(valor not in CargadorInformes.VALORES_PERMITIDOS for _, valor in casos):
                raise ValueError(
                    f'Los resultados de {abreviatura!r} contienen una etiqueta esperada no permitida.'
                )
            if referencia_casos is None:
                referencia_casos = casos
            elif casos != referencia_casos:
                raise ValueError(
                    'Todos los modelos deben evaluarse sobre los mismos casos y en el mismo orden.'
                )

        self.modelos = modelos

    @classmethod
    def _prediccion(cls, fila: dict) -> str:
        evaluacion = fila['evaluacion']
        if not isinstance(evaluacion, dict):
            return cls.PREDICCION_INVALIDA
        prediccion = evaluacion.get(CargadorInformes.CLAVE_EVALUACION)
        if (
            not isinstance(prediccion, str)
            or prediccion not in CargadorInformes.VALORES_PERMITIDOS
        ):
            return cls.PREDICCION_INVALIDA
        return prediccion

    @classmethod
    def _acierta(cls, fila: dict) -> bool:
        return cls._prediccion(fila) == fila['esperada']

    @classmethod
    def resumir(cls, modelo: dict) -> None:
        resultados = modelo['resultados']
        total = len(resultados)
        validas = sum(
            cls._prediccion(fila) != cls.PREDICCION_INVALIDA
            for fila in resultados
        )
        aciertos = sum(cls._acierta(fila) for fila in resultados)
        print(
            f"{modelo['nombre_completo']} ({modelo['abreviatura']}): "
            f'{aciertos}/{total} correctos; JSON válido: {validas}/{total}'
        )
        for valor in sorted(CargadorInformes.VALORES_PERMITIDOS):
            filas_esperadas = [
                fila for fila in resultados if fila['esperada'] == valor
            ]
            aciertos_categoria = sum(cls._acierta(fila) for fila in filas_esperadas)
            predicciones_categoria = sum(
                cls._prediccion(fila) == valor for fila in resultados
            )
            print(
                f'  {valor}: aciertos {aciertos_categoria}/{len(filas_esperadas)}; '
                f'predicciones {predicciones_categoria}/{total}'
            )

    @classmethod
    def _matriz_confusion(
        cls,
        resultados: list[dict],
        etiquetas: list[str],
    ) -> list[list[int]]:
        indices = {etiqueta: indice for indice, etiqueta in enumerate(etiquetas)}
        matriz = [[0 for _ in etiquetas] for _ in etiquetas]
        for fila in resultados:
            esperada = fila['esperada']
            predicha = cls._prediccion(fila)
            matriz[indices[esperada]][indices[predicha]] += 1
        return matriz

    def _mostrar_matrices_confusion(self) -> None:
        import matplotlib.pyplot as plt
        import numpy as np
        from sklearn.metrics import ConfusionMatrixDisplay

        etiquetas = [
            *sorted(CargadorInformes.VALORES_PERMITIDOS),
            self.PREDICCION_INVALIDA,
        ]
        columnas = min(2, len(self.modelos))
        filas = (len(self.modelos) + columnas - 1) // columnas
        figura, ejes = plt.subplots(
            filas,
            columnas,
            figsize=(7 * columnas, 5 * filas),
            squeeze=False,
        )

        for modelo, eje in zip(self.modelos, ejes.flat):
            matriz = self._matriz_confusion(modelo['resultados'], etiquetas)
            display = ConfusionMatrixDisplay(
                confusion_matrix=np.asarray(matriz),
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

        for eje in list(ejes.flat)[len(self.modelos):]:
            figura.delaxes(eje)

        figura.suptitle(
            "Matrices de confusión (filas = esperada; columnas = predicha). "
            f"'{self.PREDICCION_INVALIDA}' solo puede aparecer como predicción."
        )
        figura.tight_layout(rect=(0, 0, 1, 0.94))
        plt.show()

    def mostrar(self) -> None:
        for modelo in self.modelos:
            self.resumir(modelo)

        self._mostrar_matrices_confusion()

        print('\nDetalle por caso:')
        for indice, referencia in enumerate(self.modelos[0]['resultados']):
            predicciones = ' | '.join(
                f"{modelo['abreviatura']}: "
                f"{self._prediccion(modelo['resultados'][indice])}"
                for modelo in self.modelos
            )
            print(
                f"- {referencia['id']} | esperado: {referencia['esperada']} | "
                f'{predicciones}'
            )
