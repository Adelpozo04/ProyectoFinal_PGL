"""Generación sintética de conclusiones mediante sustitución de bloques."""

from typing import Any

from ..core import SinteticGenerator
from .conclusiones_data import CONCLUSION_VALUES


class ConclusionSinteticGenerator(SinteticGenerator):
    """Genera copias al sustituir el bloque delimitado de conclusiones.

    No modifica el fichero ni la cadena recibidos. La cadena de salida es una copia
    con el tramo entre ``inicio`` y ``fin`` reemplazado por el texto de la categoría
    solicitada. Para la categoría original devuelve el documento sin cambios.
    """

    @staticmethod
    def limites(contenido: str, configuracion: dict[str, Any]) -> tuple[int, int]:
        """Localiza la última apertura y su cierre posterior en el informe.

        Se usa ``rfind`` para localizar el último marcador de inicio, ya que algunos
        informes pueden mencionar antes el título de la sección. Si ``fin`` es ``null``,
        la sección termina al final del documento.
        """

        inicio = contenido.rfind(configuracion['inicio'])
        if inicio < 0:
            raise ValueError(
                f'No se encontró el inicio {configuracion["inicio"]!r}.'
            )

        marcador_fin = configuracion['fin']
        if marcador_fin is None:
            return inicio, len(contenido)

        fin = contenido.find(marcador_fin, inicio)
        if fin < 0:
            raise ValueError(f'No se encontró el final {marcador_fin!r}.')
        return inicio, fin

    @staticmethod
    def _normalizar_bloque(texto: str) -> str:
        """Normaliza saltos y espacios exteriores al comparar bloques originales."""

        return '\n'.join(texto.splitlines()).strip()

    def generar(
        self,
        contenido: str,
        configuracion: dict[str, Any],
        categoria: str,
    ) -> str:
        """Genera el texto de una categoría concreta sin escribir en disco.

        Si la configuración contiene ``original``, primero confirma que coincide con
        el bloque delimitado del informe. Así se evita aplicar configuraciones que
        parten de una versión distinta del documento.
        """

        if categoria not in CONCLUSION_VALUES:
            raise ValueError(f'Categoría de conclusión no permitida: {categoria!r}.')
        inicio, fin = self.limites(contenido, configuracion)

        original_configurado = configuracion.get('original')
        if original_configurado is not None:
            bloque_actual = contenido[inicio:fin].strip()
            if self._normalizar_bloque(original_configurado) != self._normalizar_bloque(
                bloque_actual
            ):
                raise ValueError('original no coincide con el bloque delimitado.')

        if categoria == configuracion['categoria_original']:
            return contenido

        sustitucion = configuracion[categoria].strip()
        return contenido[:inicio] + sustitucion + '\n\n' + contenido[fin:]
