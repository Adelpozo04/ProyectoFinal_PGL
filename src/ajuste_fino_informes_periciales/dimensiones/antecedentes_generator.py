
"""Generación de variantes sintéticas de antecedentes."""

from ..core import SinteticGenerator
from .antecedentes_data import ANTECEDENTES_VALUES


class AntecedentesSinteticGenerator(SinteticGenerator):
    """Sustituye el bloque completo de antecedentes según su categoría."""

    @staticmethod
    def _normalizar_bloque(texto: str) -> str:
        """Normaliza los extremos del bloque para poder compararlo."""

        return texto.strip()

    def limites(
        self,
        contenido: str,
        configuracion: dict,
    ) -> tuple[int, int]:
        """Localiza el bloque delimitado por inicio y fin."""

        marcador_inicio = configuracion['inicio']
        marcador_fin = configuracion['fin']

        inicio = contenido.rfind(marcador_inicio)

        if inicio < 0:
            raise ValueError(
                f'No se encontró el marcador de inicio: {marcador_inicio!r}.'
            )

        if marcador_fin is None:
            return inicio, len(contenido)

        fin = contenido.find(
            marcador_fin,
            inicio + len(marcador_inicio),
        )

        if fin < 0:
            raise ValueError(
                f'No se encontró el marcador de fin: {marcador_fin!r}.'
            )

        return inicio, fin

    def generar(
        self,
        contenido: str,
        configuracion: dict,
        categoria: str,
    ) -> str:
        """Genera el documento con la categoría de antecedentes indicada."""

        if categoria not in ANTECEDENTES_VALUES:
            raise ValueError(
                f'Categoría de antecedentes no permitida: {categoria!r}.'
            )

        inicio, fin = self.limites(contenido, configuracion)
        bloque_actual = contenido[inicio:fin]

        original = configuracion.get('original')

        if (
            original is not None
            and self._normalizar_bloque(original)
            != self._normalizar_bloque(bloque_actual)
        ):
            raise ValueError(
                'El bloque original de antecedentes no coincide con el '
                'contenido del informe.'
            )

        if categoria == configuracion['categoria_original']:
            return contenido

        texto_reemplazo = configuracion[categoria].strip()

        if not texto_reemplazo:
            raise ValueError(
                f'El texto de antecedentes para la categoría '
                f'{categoria!r} está vacío.'
            )

        return (
            contenido[:inicio]
            + texto_reemplazo
            + '\n\n'
            + contenido[fin:]
        )
