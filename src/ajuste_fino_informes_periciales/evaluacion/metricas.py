"""Cálculo de métricas para resultados de evaluación multidimensional."""

from collections.abc import Iterable

from ..core import DimensionSpec


class Metricas:
    """Calcula validez, aciertos y matrices para las dimensiones indicadas."""

    PREDICCION_INVALIDA = 'sin JSON válido'

    def __init__(self, dimension_specs: Iterable[DimensionSpec]) -> None:
        self.dimension_specs = list(dimension_specs)
        if not self.dimension_specs:
            raise ValueError('Debe indicarse al menos una dimensión.')
        if any(
            self.PREDICCION_INVALIDA in especificacion.valores_permitidos
            for especificacion in self.dimension_specs
        ):
            raise ValueError(
                f'El valor reservado {self.PREDICCION_INVALIDA!r} no puede ser '
                'una categoría de dimensión.'
            )
        self._especificaciones = {
            especificacion.id: especificacion
            for especificacion in self.dimension_specs
        }
        if len(self._especificaciones) != len(self.dimension_specs):
            raise ValueError('No se pueden usar dimensiones repetidas.')

    @property
    def ids_dimensiones(self) -> tuple[str, ...]:
        """Devuelve los identificadores en el orden del contrato."""

        return tuple(self._especificaciones)

    def especificacion(self, dimension_id: str) -> DimensionSpec:
        """Devuelve el contrato asociado a un identificador."""

        try:
            return self._especificaciones[dimension_id]
        except KeyError as error:
            raise ValueError(f'Dimensión desconocida: {dimension_id!r}.') from error

    def dimensiones_fila(self, fila: dict) -> tuple[str, ...]:
        """Devuelve las dimensiones etiquetadas en un caso, en orden de contrato.

        Un informe puede no cubrir todas las dimensiones; las ausentes no se evalúan.
        """

        esperada = fila.get('esperada')
        if (
            not isinstance(esperada, dict)
            or not esperada
            or not set(esperada) <= set(self._especificaciones)
        ):
            raise ValueError(
                'Cada resultado debe incluir la salida esperada de sus dimensiones.'
            )
        return tuple(
            dimension_id
            for dimension_id in self._especificaciones
            if dimension_id in esperada
        )

    def filas_evaluables(self, resultados: list[dict], dimension_id: str) -> list[dict]:
        """Filtra los casos que tienen etiqueta para una dimensión."""

        self.especificacion(dimension_id)
        return [
            fila for fila in resultados if dimension_id in self.dimensiones_fila(fila)
        ]

    def salida_valida(self, fila: dict) -> bool:
        """Indica si la respuesta cumple el contrato de las dimensiones del caso."""

        evaluacion = fila.get('evaluacion')
        if not isinstance(evaluacion, dict):
            return False
        dimension_ids = self.dimensiones_fila(fila)
        if set(evaluacion) != set(dimension_ids):
            return False
        return all(
            evaluacion[dimension_id]
            in self._especificaciones[dimension_id].valores_permitidos
            for dimension_id in dimension_ids
        )

    def valor_esperado(self, fila: dict, dimension_id: str) -> str:
        """Obtiene y valida la etiqueta esperada de una dimensión."""

        especificacion = self.especificacion(dimension_id)
        if dimension_id not in self.dimensiones_fila(fila):
            raise ValueError(f'El caso no tiene etiqueta para {dimension_id!r}.')
        valor = fila['esperada'][dimension_id]
        if valor not in especificacion.valores_permitidos:
            raise ValueError(
                f'Etiqueta esperada no permitida para {dimension_id}: {valor!r}.'
            )
        return valor

    def obtener_prediccion(self, fila: dict, dimension_id: str) -> str:
        """Obtiene una predicción o el marcador común de salida inválida."""

        self.especificacion(dimension_id)
        if not self.salida_valida(fila):
            return self.PREDICCION_INVALIDA
        return fila['evaluacion'][dimension_id]

    def acierta(self, fila: dict, dimension_id: str) -> bool:
        """Indica si una dimensión concreta coincide con su etiqueta esperada."""

        return self.obtener_prediccion(fila, dimension_id) == self.valor_esperado(
            fila, dimension_id
        )

    def acierta_todas(self, fila: dict) -> bool:
        """Indica si el modelo acertó todas las dimensiones de un caso."""

        return self.salida_valida(fila) and all(
            self.acierta(fila, dimension_id)
            for dimension_id in self.dimensiones_fila(fila)
        )

    def matriz_confusion(
        self,
        resultados: list[dict],
        dimension_id: str,
    ) -> list[list[int]]:
        """Construye la matriz esperado/predicho de una dimensión."""

        especificacion = self.especificacion(dimension_id)
        etiquetas = [
            *sorted(especificacion.valores_permitidos),
            self.PREDICCION_INVALIDA,
        ]
        indices = {etiqueta: indice for indice, etiqueta in enumerate(etiquetas)}
        matriz = [[0 for _ in etiquetas] for _ in etiquetas]
        for fila in self.filas_evaluables(resultados, dimension_id):
            esperada = self.valor_esperado(fila, dimension_id)
            prediccion = self.obtener_prediccion(fila, dimension_id)
            matriz[indices[esperada]][indices[prediccion]] += 1
        return matriz

    def etiquetas_matriz(self, dimension_id: str) -> list[str]:
        """Devuelve las etiquetas de filas y columnas de una matriz."""

        especificacion = self.especificacion(dimension_id)
        return [
            *sorted(especificacion.valores_permitidos),
            self.PREDICCION_INVALIDA,
        ]
