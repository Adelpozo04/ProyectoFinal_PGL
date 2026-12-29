
"""Generación de variantes sintéticas independientes de registro lingüístico."""

from ..core import SinteticGenerator
from .registro_linguistico_data import REGISTRO_LINGUISTICO_VALUES


class RegistroLinguisticoSinteticGenerator(SinteticGenerator):
    """Aplica sustituciones independientes de fragmentos del informe."""

    @staticmethod
    def _aplicar_variante(
        contenido: str,
        variante: dict,
    ) -> str:
        """Aplica una única sustitución sin modificar el contenido original."""

        texto_original = variante['texto_original']
        texto_modificado = variante['texto_modificado']

        posicion = contenido.find(texto_original)

        if posicion < 0:
            raise ValueError(
                f'No se encontró texto_original para la variante '
                f'{variante["id"]!r}.'
            )

        if contenido.find(texto_original, posicion + len(texto_original)) >= 0:
            raise ValueError(
                f'texto_original aparece más de una vez para la variante '
                f'{variante["id"]!r}.'
            )

        return (
            contenido[:posicion]
            + texto_modificado
            + contenido[posicion + len(texto_original):]
        )

    def generar_variantes(
        self,
        contenido: str,
        configuracion: dict,
    ) -> list[dict[str, str]]:
        """Genera todas las variantes declaradas de forma independiente.

        Cada variante parte del mismo contenido original recibido.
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
        configuracion: dict,
        categoria: str,
    ) -> str:
        """Genera una categoría cuando existe una única variante asociada."""

        if categoria not in REGISTRO_LINGUISTICO_VALUES:
            raise ValueError(
                f'Categoría de registro lingüístico no permitida: {categoria!r}.'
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
                f'No hay ninguna variante de registro lingüístico '
                f'para la categoría {categoria!r}.'
            )

        if len(variantes) > 1:
            raise ValueError(
                f'Hay varias variantes de registro lingüístico para la categoría '
                f'{categoria!r}. Debe utilizarse generar_variantes() '
                'para conservar sus identificadores.'
            )

        return self._aplicar_variante(contenido, variantes[0])
