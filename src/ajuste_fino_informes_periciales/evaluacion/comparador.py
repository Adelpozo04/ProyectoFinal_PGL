"""Comparación multidimensional de configuraciones de modelo."""

import json
from collections.abc import Iterable

from ..core import DimensionSpec
from ..dimension_factory import DimensionFactory
from ..utils.logger import logger
from .matrices import MatricesConfusion
from .metricas import Metricas


class ComparadorResultados:
    """Valida, resume y compara resultados para todas las dimensiones activas."""

    def __init__(
        self,
        modelos: list[dict],
        dimension_specs: Iterable[DimensionSpec] | None = None,
    ) -> None:
        if not modelos:
            raise ValueError('Debe proporcionarse al menos un modelo.')
        if dimension_specs is None:
            dimension_specs = (
                handler.spec for handler in DimensionFactory().CreateDimensions()
            )
        self.metricas = Metricas(dimension_specs)
        self.matrices = MatricesConfusion(self.metricas)
        self._validar_modelos(modelos)
        self.modelos = modelos

    def _validar_modelos(self, modelos: list[dict]) -> None:
        abreviaturas = set()
        referencia_casos = None
        campos_modelo = {'nombre_completo', 'abreviatura', 'resultados'}
        for modelo in modelos:
            if not isinstance(modelo, dict) or not campos_modelo.issubset(modelo):
                raise ValueError(
                    'Cada modelo debe incluir nombre_completo, abreviatura y resultados.'
                )
            nombre = modelo['nombre_completo']
            if not isinstance(nombre, str) or not nombre.strip():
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
            casos = []
            for fila in resultados:
                if not isinstance(fila, dict) or not {
                    'id', 'esperada', 'evaluacion'
                }.issubset(fila):
                    raise ValueError(
                        f'Los resultados de {abreviatura!r} contienen una fila inválida.'
                    )
                self._validar_esperada(fila, abreviatura)
                casos.append((fila['id'], self._ordenar_esperada(fila['esperada'])))

            if referencia_casos is None:
                referencia_casos = casos
            elif casos != referencia_casos:
                raise ValueError(
                    'Todos los modelos deben evaluarse sobre los mismos casos y orden.'
                )

    def _validar_esperada(self, fila: dict, abreviatura: str) -> None:
        try:
            for dimension_id in self.metricas.dimensiones_fila(fila):
                self.metricas.valor_esperado(fila, dimension_id)
        except ValueError as error:
            raise ValueError(
                f'Los resultados de {abreviatura!r} no cumplen el contrato '
                'multidimensional.'
            ) from error

    def _ordenar_esperada(self, esperada: dict) -> tuple[tuple[str, str], ...]:
        return tuple(
            (dimension_id, esperada[dimension_id])
            for dimension_id in self.metricas.ids_dimensiones
            if dimension_id in esperada
        )

    def resumir(self, modelo: dict) -> None:
        """Muestra exactitud global y detalle de cada dimensión del modelo."""

        resultados = modelo['resultados']
        total = len(resultados)
        validas = sum(self.metricas.salida_valida(fila) for fila in resultados)
        correctas = sum(self.metricas.acierta_todas(fila) for fila in resultados)
        logger.info(
            f"{modelo['nombre_completo']} ({modelo['abreviatura']}): "
            f'{correctas}/{total} correctos; JSON válido: {validas}/{total}'
        )

        varias_dimensiones = len(self.metricas.ids_dimensiones) > 1
        for dimension_id in self.metricas.ids_dimensiones:
            especificacion = self.metricas.especificacion(dimension_id)
            evaluables = self.metricas.filas_evaluables(resultados, dimension_id)
            total_dimension = len(evaluables)
            if not evaluables:
                logger.info(f'  {dimension_id}: sin casos')
                continue
            aciertos_dimension = sum(
                self.metricas.acierta(fila, dimension_id) for fila in evaluables
            )
            sangria = '  '
            if varias_dimensiones:
                logger.info(
                    f'  {dimension_id}: aciertos {aciertos_dimension}/{total_dimension}'
                )
                sangria = '    '
            for valor in sorted(especificacion.valores_permitidos):
                esperadas = [
                    fila
                    for fila in evaluables
                    if self.metricas.valor_esperado(fila, dimension_id) == valor
                ]
                aciertos = sum(
                    self.metricas.acierta(fila, dimension_id) for fila in esperadas
                )
                predicciones = sum(
                    self.metricas.obtener_prediccion(fila, dimension_id) == valor
                    for fila in evaluables
                )
                logger.info(
                    f'{sangria}{valor}: aciertos {aciertos}/{len(esperadas)}; '
                    f'predicciones {predicciones}/{total_dimension}'
                )

    def _mostrar_matrices_confusion(self) -> None:
        self.matrices.mostrar(self.modelos)

    def _formatear_prediccion(self, fila: dict) -> str:
        predicciones = {
            dimension_id: self.metricas.obtener_prediccion(fila, dimension_id)
            for dimension_id in self.metricas.dimensiones_fila(fila)
        }
        if len(predicciones) == 1:
            return next(iter(predicciones.values()))
        return json.dumps(predicciones, ensure_ascii=False)

    def mostrar(self, mostrar_matrices: bool = True) -> None:
        """Muestra resúmenes, matrices opcionales y detalle por caso."""

        for modelo in self.modelos:
            self.resumir(modelo)
        if mostrar_matrices:
            self._mostrar_matrices_confusion()

        logger.info('Detalle por caso')
        for indice, referencia in enumerate(self.modelos[0]['resultados']):
            predicciones = ' | '.join(
                f"{modelo['abreviatura']}: "
                f'{self._formatear_prediccion(modelo["resultados"][indice])}'
                for modelo in self.modelos
            )
            logger.info(
                f"- {referencia['id']} | "
                f'esperado: {json.dumps(referencia["esperada"], ensure_ascii=False)} | '
                f'{predicciones}'
            )
