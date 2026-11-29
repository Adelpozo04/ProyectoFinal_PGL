from ..datos import CargadorInformes
from ..utils.logger import logger
from .matrices import mostrar_matrices_confusion
from .metricas import PREDICCION_INVALIDA, acierta, matriz_confusion, obtener_prediccion


class ComparadorResultados:
    """Resume y compara resultados de varias configuraciones de modelo."""

    PREDICCION_INVALIDA = PREDICCION_INVALIDA

    def __init__(self, modelos: list[dict]):
        if not modelos:
            raise ValueError('Debe proporcionarse al menos un modelo.')

        abreviaturas = set()
        referencia_casos = None
        for modelo in modelos:
            if not isinstance(modelo, dict) or not {
                'nombre_completo', 'abreviatura', 'resultados'
            }.issubset(modelo):
                raise ValueError(
                    'Cada modelo debe incluir nombre_completo, abreviatura y resultados.'
                )
            if not isinstance(modelo['nombre_completo'], str) or not modelo['nombre_completo'].strip():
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
                    f'Los resultados de {abreviatura!r} contienen una etiqueta no permitida.'
                )
            if referencia_casos is None:
                referencia_casos = casos
            elif casos != referencia_casos:
                raise ValueError(
                    'Todos los modelos deben evaluarse sobre los mismos casos y orden.'
                )
        self.modelos = modelos

    @classmethod
    def _prediccion(cls, fila: dict) -> str:
        return obtener_prediccion(fila)

    @classmethod
    def _acierta(cls, fila: dict) -> bool:
        return acierta(fila)

    @classmethod
    def resumir(cls, modelo: dict) -> None:
        resultados = modelo['resultados']
        total = len(resultados)
        validas = sum(obtener_prediccion(fila) != PREDICCION_INVALIDA for fila in resultados)
        correctas = sum(acierta(fila) for fila in resultados)
        logger.info(
            f"{modelo['nombre_completo']} ({modelo['abreviatura']}): "
            f'{correctas}/{total} correctos; JSON válido: {validas}/{total}'
        )
        for valor in sorted(CargadorInformes.VALORES_PERMITIDOS):
            esperadas = [fila for fila in resultados if fila['esperada'] == valor]
            aciertos = sum(acierta(fila) for fila in esperadas)
            predicciones = sum(obtener_prediccion(fila) == valor for fila in resultados)
            logger.info(
                f'  {valor}: aciertos {aciertos}/{len(esperadas)}; '
                f'predicciones {predicciones}/{total}'
            )

    @classmethod
    def _matriz_confusion(cls, resultados: list[dict], etiquetas: list[str]) -> list[list[int]]:
        return matriz_confusion(resultados, etiquetas)

    def _mostrar_matrices_confusion(self) -> None:
        mostrar_matrices_confusion(self.modelos)

    def mostrar(self, mostrar_matrices: bool = True) -> None:
        for modelo in self.modelos:
            self.resumir(modelo)
        if mostrar_matrices:
            self._mostrar_matrices_confusion()

        logger.info('Detalle por caso')
        for indice, referencia in enumerate(self.modelos[0]['resultados']):
            predicciones = ' | '.join(
                f"{modelo['abreviatura']}: "
                f'{obtener_prediccion(modelo["resultados"][indice])}'
                for modelo in self.modelos
            )
            logger.info(
                f"- {referencia['id']} | esperado: {referencia['esperada']} | "
                f'{predicciones}'
            )
