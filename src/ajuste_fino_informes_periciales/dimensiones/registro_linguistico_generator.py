
"""Generación sintética de registro lingüístico mediante sustitución de bloques."""

from typing import Any

from ..core import SinteticGenerator
from .registro_linguistico_data import REGISTRO_LINGUISTICO_VALUES


class RegistroLinguisticoSinteticGenerator(SinteticGenerator):
    """Sustituye varios bloques delimitados según la categoría solicitada."""

    @staticmethod
    def limites(
        contenido: str,
        configuracion: dict[str, Any],
    ) -> tuple[list[int], list[int]]:
        """Localiza los inicios y finales de todos los bloques."""

        inicios = []
        finales = []

        for marcador_inicio, marcador_fin in zip(
            configuracion['inicio'],
            configuracion['fin'],
        ):
            inicio = contenido.rfind(marcador_inicio)

            if inicio < 0:
                raise ValueError(
                    f'No se encontró el inicio {marcador_inicio!r}.'
                )

            if inicios and inicio <= inicios[-1]:
                raise ValueError(
                    'Los bloques de registro lingüístico no aparecen '
                    'en el orden esperado.'
                )

            if marcador_fin is None:
                fin = len(contenido)
            else:
                fin = contenido.find(
                    marcador_fin,
                    inicio + len(marcador_inicio),
                )

                if fin < 0:
                    raise ValueError(
                        f'No se encontró el final {marcador_fin!r}.'
                    )

            if fin < inicio + len(marcador_inicio):
                raise ValueError(
                    f'El final {marcador_fin!r} aparece antes del '
                    f'contenido delimitado por {marcador_inicio!r}.'
                )

            if inicios and inicio < finales[-1]:
                raise ValueError(
                    'Los bloques delimitados de registro lingüístico '
                    'se solapan.'
                )

            inicios.append(inicio)
            finales.append(fin)

        return inicios, finales

    @staticmethod
    def _normalizar_bloque(texto: str) -> str:
        """Normaliza los saltos y espacios exteriores al comparar bloques."""

        return '\n'.join(texto.splitlines()).strip()

    def generar(
        self,
        contenido: str,
        configuracion: dict[str, Any],
        categoria: str,
    ) -> str:
        """Genera el documento sustituyendo todos los bloques de la categoría."""

        if categoria not in REGISTRO_LINGUISTICO_VALUES:
            raise ValueError(
                f'Categoría de registro lingüístico no permitida: {categoria!r}.'
            )

        inicios, finales = self.limites(contenido, configuracion)

        originales = configuracion.get('original')

        if originales is not None:
            for indice, (inicio, fin) in enumerate(zip(inicios, finales)):
                bloque_actual = contenido[inicio:fin]

                if self._normalizar_bloque(originales[indice]) != (
                    self._normalizar_bloque(bloque_actual)
                ):
                    raise ValueError(
                        f'El bloque original de registro lingüístico '
                        f'{indice} no coincide con el informe.'
                    )

        if categoria == configuracion['categoria_original']:
            return contenido

        sustituciones = configuracion[categoria]

        if len(sustituciones) != len(inicios):
            raise ValueError(
                f'La categoría {categoria!r} no contiene una sustitución '
                'para cada bloque delimitado.'
            )

        contenido_procesado = contenido

        # Se sustituyen de derecha a izquierda para conservar los índices.
        for indice in reversed(range(len(inicios))):
            inicio = inicios[indice]
            fin = finales[indice]
            sustitucion = sustituciones[indice].strip()

            contenido_procesado = (
                contenido_procesado[:inicio]
                + sustitucion
                + '\n\n'
                + contenido_procesado[fin:]
            )

        return contenido_procesado
