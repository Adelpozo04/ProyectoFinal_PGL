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

    def salida_valida(self, fila: dict) -> bool:
        """Indica si la respuesta completa cumple el contrato de todas las dimensiones."""

        evaluacion = fila.get('evaluacion')
        if not isinstance(evaluacion, dict):
            return False
        if set(evaluacion) != set(self._especificaciones):
            return False
        return all(
            evaluacion[dimension_id] in especificacion.valores_permitidos
            for dimension_id, especificacion in self._especificaciones.items()
        )

    def valor_esperado(self, fila: dict, dimension_id: str) -> str:
        """Obtiene y valida la etiqueta esperada de una dimensión."""

        especificacion = self.especificacion(dimension_id)
        esperada = fila.get('esperada')
        if not isinstance(esperada, dict) or set(esperada) != set(self._especificaciones):
            raise ValueError(
                'Cada resultado debe incluir la salida esperada completa por dimensión.'
            )
        valor = esperada[dimension_id]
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
            for dimension_id in self._especificaciones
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
        for fila in resultados:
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
