
"""Generación de variantes sintéticas independientes de antecedentes."""

from typing import Any

from ..core import SinteticGenerator
from .antecedentes_data import ANTECEDENTES_VALUES


class AntecedentesSinteticGenerator(SinteticGenerator):
    """Aplica modificaciones localizadas e independientes en los antecedentes.

    Cada variante parte del contenido original recibido. Las modificaciones se
    localizan mediante dos anclas de texto y se comprueba que el fragmento
    original aparece una sola vez dentro de la región delimitada.

    El generador no modifica archivos ni altera el contenido de entrada.
    """

    @staticmethod
    def _buscar_ancla(contenido: str, ancla: str, nombre: str) -> int:
        """Localiza una ancla y exige que aparezca una única vez."""

        if not ancla:
            raise ValueError(f'El ancla {nombre} está vacía.')

        posicion = contenido.find(ancla)

        if posicion < 0:
            raise ValueError(f'No se encontró el ancla {nombre}: {ancla!r}.')

        if contenido.find(ancla, posicion + len(ancla)) >= 0:
            raise ValueError(
                f'El ancla {nombre} aparece más de una vez: {ancla!r}.'
            )

        return posicion

    @classmethod
    def _limites_region(
        cls,
        contenido: str,
        ubicacion: dict[str, Any],
    ) -> tuple[int, int]:
        """Calcula la región delimitada por las dos anclas."""

        texto_anterior = ubicacion['texto_anterior']
        texto_posterior = ubicacion['texto_posterior']

        inicio = 0
        fin = len(contenido)

        if texto_anterior:
            posicion_anterior = cls._buscar_ancla(
                contenido,
                texto_anterior,
                'texto_anterior',
            )
            inicio = posicion_anterior + len(texto_anterior)

        if texto_posterior:
            posicion_posterior = cls._buscar_ancla(
                contenido,
                texto_posterior,
                'texto_posterior',
            )
            fin = posicion_posterior

        if inicio > fin:
            raise ValueError(
                'Las anclas no aparecen en el orden esperado: '
                'texto_anterior debe preceder a texto_posterior.'
            )

        return inicio, fin

    @classmethod
    def _aplicar_variante(
        cls,
        contenido: str,
        variante: dict[str, Any],
    ) -> str:
        """Aplica una única sustitución sin modificar el contenido original."""

        inicio, fin = cls._limites_region(
            contenido,
            variante['ubicacion'],
        )

        region = contenido[inicio:fin]
        texto_original = variante['texto_original']
        texto_modificado = variante['texto_modificado']

        posicion = region.find(texto_original)

        if posicion < 0:
            raise ValueError(
                f'No se encontró texto_original para la variante '
                f'{variante["id"]!r} dentro de la región delimitada.'
            )

        if region.find(texto_original, posicion + len(texto_original)) >= 0:
            raise ValueError(
                f'texto_original aparece más de una vez en la región '
                f'de la variante {variante["id"]!r}.'
            )

        region_modificada = (
            region[:posicion]
            + texto_modificado
            + region[posicion + len(texto_original):]
        )

        return (
            contenido[:inicio]
            + region_modificada
            + contenido[fin:]
        )

    def generar_variantes(
        self,
        contenido: str,
        configuracion: dict[str, Any],
    ) -> list[dict[str, str]]:
        """Genera todas las variantes declaradas de forma independiente.

        Cada elemento devuelto contiene el identificador, la categoría y el
        Markdown generado. Todas las variantes parten del mismo contenido.
        """

        resultados = []

        for variante in configuracion['variantes']:
            contenido_generado = self._aplicar_variante(
                contenido,
                variante,
            )

            resultados.append({
                'id': variante['id'],
                'categoria': variante['categoria'],
                'contenido': contenido_generado,
            })

        return resultados

    def generar(
        self,
        contenido: str,
        configuracion: dict[str, Any],
        categoria: str,
    ) -> str:
        """Genera una categoría cuando existe una única variante asociada."""

        if categoria not in ANTECEDENTES_VALUES:
            raise ValueError(
                f'Categoría de antecedentes no permitida: {categoria!r}.'
            )

        if categoria == configuracion['categoria_original']:
            return contenido

        variantes = [
            variante
            for variante in configuracion['variantes']
            if variante['categoria'] == categoria
        ]

        if not variantes:
            raise ValueError(
                f'No hay ninguna variante de antecedentes '
                f'para la categoría {categoria!r}.'
            )

        if len(variantes) > 1:
            raise ValueError(
                f'Hay varias variantes de antecedentes para la categoría '
                f'{categoria!r}. Debe utilizarse generar_variantes() '
                'para conservar sus identificadores.'
            )

        return self._aplicar_variante(contenido, variantes[0])
