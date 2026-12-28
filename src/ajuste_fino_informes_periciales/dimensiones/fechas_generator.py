"""Generación sintética de fechas mediante sustitución de multiples bloques del texto."""

from typing import Any

from ..core import SinteticGenerator
from .fechas_data import FECHAS_VALUES

class FechasSinteticGenerator(SinteticGenerator):
    """Genera copias al sustituir los distintos bloques delimitados de fechas.
    
    No modifica el fichero ni la cadena recibidos. La cadena de salida es una copia
    con el tramo entre ``inicio`` y ``fin`` reemplazado por el texto de la categoría
    solicitada. Para la categoría original devuelve el documento sin cambios.
    """

    @staticmethod
    def limites(contenido: str, configuracion: dict[str, Any]) -> tuple[list[int], list[int]]:
        """Localiza la última apertura y su cierre posterior en el informe.

        Se usa ``rfind`` para localizar el último marcador de inicio, ya que algunos
        informes pueden mencionar antes el título de la sección. Si ``fin`` es ``null``,
        la sección termina al final del documento.
        """
        inicios = []
        finales = []

        for index, data in enumerate(configuracion['inicio']):
            inicio = contenido.rfind(configuracion['inicio'][index])
            if inicio < 0:
                raise ValueError(
                    f'No se encontró el inicio {configuracion["inicio"]!r}.'
                )

            inicios.append(inicio)

            marcador_fin = configuracion['fin'][index]

            if marcador_fin is None:
                finales.append(len(contenido))
                continue

            fin = contenido.find(marcador_fin, inicio)
            if fin < 0:
                raise ValueError(f'No se encontró el final {marcador_fin!r}.')

            finales.append(fin)
            
        return inicios, finales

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

        if categoria not in FECHAS_VALUES:
            raise ValueError(f'Categoría de fechas no permitida: {categoria!r}.')
        
        inicios, finales = self.limites(contenido, configuracion)

        contenido_procesado = contenido

        for i, data in enumerate(inicios):
            original_configurado = configuracion.get('original')[i]
            if original_configurado is not None:
                bloque_actual = contenido_procesado[inicios[i]:finales[i]].strip()
                if self._normalizar_bloque(original_configurado) != self._normalizar_bloque(
                    bloque_actual
                ):
                    print("ORIGINAL: ", self._normalizar_bloque(original_configurado))
                    print("BLOQUE ACTUAL: ", self._normalizar_bloque(bloque_actual))
                    raise ValueError('original no coincide con el bloque delimitado o se han cambiado dos regiones iguales')

            if categoria == configuracion['categoria_original']:
                return contenido

            sustitucion = configuracion[categoria][i].strip()

            longitud_anterior = finales[i] - inicios[i]
            longitud_nueva = len(sustitucion) + 2  # Por los dos saltos de línea

            diferencia = longitud_nueva - longitud_anterior

            contenido_procesado = contenido_procesado[:inicios[i]] + sustitucion + '\n\n' + contenido_procesado[finales[i]:]

            # Actualizar índices de las siguientes regiones
            for j in range(i + 1, len(inicios)):
                inicios[j] += diferencia
                finales[j] += diferencia

        return contenido_procesado