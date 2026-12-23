"""Generación sintética de índices mediante reordenación de secciones."""

import re
import unicodedata
from typing import Any

from ..core import SinteticGenerator
from .indices_data import INDICES_VALUES, INDICES_VARIANT_FIELDS


class IndicesSinteticGenerator(SinteticGenerator):
    """Reordena bloques completos de secciones sin separar título y contenido."""

    @staticmethod
    def _posiciones(
        lineas: list[str],
        configuracion: dict[str, Any],
    ) -> list[int]:
        """Localiza en el documento los encabezados declarados como originales.

        Cada encabezado debe aparecer exactamente una vez y en el orden de la
        configuración. Devolver sus posiciones permite sustituir solo esas líneas
        posteriormente sin modificar el contenido de las secciones.
        """

        originales = configuracion['original']
        posiciones = []
        indice_previo = -1
        hay_indice = any(
            'indice' in IndicesSinteticGenerator._normalizar_titulo(encabezado)
            for encabezado in originales
        )

        for encabezado in originales:
            coincidencias = [
                indice
                for indice, linea in enumerate(lineas)
                if linea.strip() == encabezado
            ]
            candidatos = [
                indice
                for indice in coincidencias
                if indice > indice_previo
            ]
            if hay_indice and 'indice' not in (
                IndicesSinteticGenerator._normalizar_titulo(encabezado)
            ):
                # En índices Markdown, cada entrada puede repetir literalmente el encabezado real. Una vez localizado el índice, el delimitador de
                # cuerpo es la última aparición posterior.
                candidatos = candidatos[-1:]
            if len(candidatos) != 1:
                if coincidencias and all(
                    indice <= indice_previo for indice in coincidencias
                ):
                    raise ValueError(
                        'Los encabezados originales no aparecen en el '
                        'orden configurado.'
                    )
                raise ValueError(
                    f'El encabezado original {encabezado!r} debe aparecer '
                    f'una sola vez o quedar identificado después del índice.'
                )
            indice_actual = candidatos[0]
            if indice_actual <= indice_previo:
                raise ValueError(
                    'Los encabezados originales no aparecen en el orden configurado.'
                )
            posiciones.append(indice_actual)
            indice_previo = indice_actual

        return posiciones

    @staticmethod
    def _renumerar_encabezado(origen: str, destino: str) -> str:
        """Aplica al título móvil la numeración del hueco que va a ocupar.

        La lista "incorrecta" contiene encabezados de "original" en otro orden.
        Esos encabezados actúan como identificadores del bloque que debe moverse.
        Cuando tienen numeración, se conserva el número de la posición de destino y
        se combina con el título de la sección que se desplaza:

        ""2. DESCRIPCIÓN"" movida a la posición ""1. INTRODUCCIÓN""
        se convierte en ""1. DESCRIPCIÓN"". Así el error afecta al orden semántico
        de las secciones, no a la secuencia numérica.

        Si el encabezado no está numerado, la coincidencia exacta sigue
        identificando el bloque, pero el título se conserva sin renumerar.
        """

        patron = re.compile(
            r'^(?P<marcas>#{1,6}\s+)?'
            r'(?P<numero>\d+(?:\.\d+)*)'
            r'(?P<separador>[.)-]+\s*)'
            r'(?P<titulo>.+)$'
        )
        encabezado_origen = patron.match(origen)
        encabezado_destino = patron.match(destino)
        if encabezado_origen is None or encabezado_destino is None:
            return origen
        return (
            f'{encabezado_destino.group("marcas") or ""}'
            f'{encabezado_destino.group("numero")}'
            f'{encabezado_destino.group("separador")}'
            f'{encabezado_origen.group("titulo")}'
        )

    @classmethod
    def _renumerar_bloque(
        cls,
        bloque: list[str],
        origen: str,
        destino: str,
    ) -> list[str]:
        """Renombra el encabezado móvil y las subsecciones numeradas que contiene.

        El primer título adopta directamente la numeración del hueco de destino.
        En las líneas restantes solo se ajustan descendientes explícitos: al mover
        la sección "3" bajo la numeración "2", una subsección "3.1" pasa a ser
        "2.1". No se modifica una línea que comparte el número principal sin ser
        un encabezado descendiente, como una lista numerada del cuerpo.
        """

        patron = re.compile(
            r'^(?P<marcas>#{1,6}\s+)?'
            r'(?P<numero>\d+(?:\.\d+)*)'
            r'(?P<separador>[.)-]+\s*)'
            r'(?P<titulo>.+)$'
        )
        encabezado_origen = patron.match(origen)
        encabezado_destino = patron.match(destino)
        resultado = list(bloque)
        terminador = (
            '\r\n'
            if resultado[0].endswith('\r\n')
            else '\n'
            if resultado[0].endswith('\n')
            else ''
        )
        resultado[0] = cls._renumerar_encabezado(origen, destino) + terminador

        if encabezado_origen is None or encabezado_destino is None:
            return resultado
        numero_origen = encabezado_origen.group('numero')
        numero_destino = encabezado_destino.group('numero')
        prefijo_descendiente = numero_origen + '.'
        titulo_origen = cls._normalizar_titulo(encabezado_origen.group('titulo'))

        for indice, linea in enumerate(resultado[1:], start=1):
            contenido = linea.rstrip('\r\n')
            final_linea = linea[len(contenido):]
            descendiente = patron.match(contenido.strip())
            if (
                descendiente is None
                or (
                    not descendiente.group('numero').startswith(
                        prefijo_descendiente
                    )
                    and not (
                        descendiente.group('numero') == numero_origen
                        and cls._normalizar_titulo(
                            descendiente.group('titulo')
                        ) == titulo_origen
                    )
                )
            ):
                continue
            nueva_numeracion = (
                numero_destino
                + descendiente.group('numero')[len(numero_origen):]
            )
            espacios = contenido[:len(contenido) - len(contenido.lstrip())]
            resultado[indice] = (
                espacios
                + (descendiente.group('marcas') or '')
                + nueva_numeracion
                + descendiente.group('separador')
                + descendiente.group('titulo')
                + final_linea
            )
        return resultado

    @staticmethod
    def _normalizar_titulo(encabezado: str) -> str:
        """Obtiene una clave comparable a partir del título de una sección."""

        texto = re.sub(r'^(?:#{1,6}\s+|[-*+]\s+)', '', encabezado.strip())
        texto = re.sub(r'^\d+(?:\.\d+)*[.)-]+\s*', '', texto)
        texto = re.sub(r'\s+\d+\s*$', '', texto)
        texto = unicodedata.normalize('NFKD', texto)
        texto = ''.join(
            caracter
            for caracter in texto
            if not unicodedata.combining(caracter)
        )
        return ''.join(re.findall(r'[a-z0-9]+', texto.casefold()))

    @staticmethod
    def _encabezado_sin_markdown(encabezado: str) -> str:
        """Devuelve el encabezado sin marcas de nivel Markdown."""

        return re.sub(r'^#{1,6}\s+', '', encabezado.strip())

    @staticmethod
    def _numero_seccion(encabezado: str) -> str | None:
        """Extrae la numeración principal de una sección o entrada de índice."""

        texto = re.sub(r'^(?:#{1,6}|[-*+])\s+', '', encabezado.strip())
        coincidencia = re.match(r'^(\d+(?:\.\d+)*)[.)-]+\s*', texto)
        return coincidencia.group(1) if coincidencia else None

    @classmethod
    def _actualizar_referencias(
        cls,
        texto: str,
        correspondencias: list[tuple[str, str]],
    ) -> str:
        """Actualiza referencias completas a secciones que cambiaron de numeración.

            Solo se sustituye una mención que contiene el encabezado completo, sin
            marcas Markdown. Así no se renombrar ocurrencias genéricas del nombre de una
            sección dentro de una explicación.
        """

        resultado = texto
        for origen, destino in correspondencias:
            antiguo = cls._encabezado_sin_markdown(origen)
            nuevo = cls._encabezado_sin_markdown(destino)
            if antiguo == nuevo:
                continue
            patron = re.compile(
                r'(?<![\w])'
                + r'\s+'.join(re.escape(parte) for parte in antiguo.split())
                + r'(?![\w])',
                flags=re.IGNORECASE,
            )
            resultado = patron.sub(lambda _: nuevo, resultado)
        return resultado

    @classmethod
    def _reordenar_indices(
        cls,
        bloques: dict[str, list[str]],
        originales: list[str],
        orden_nuevo: list[str],
        nuevos_encabezados: dict[str, str],
    ) -> None:
        """Reordena líneas reconocibles del índice dentro del bloque "ÍNDICE".

            Una línea se considera entrada de índice cuando contiene el título
            normalizado de una sección configurada. Se conserva su número de página,
            pero recibe la numeración definitiva y la posición del orden sintético.
        """

        encabezado_indice = next(
            (
                encabezado
                for encabezado in originales
                if 'indice' in cls._normalizar_titulo(encabezado)
            ),
            None,
        )
        if encabezado_indice is None:
            return

        lineas = bloques[encabezado_indice]
        titulos = {
            cls._normalizar_titulo(encabezado): encabezado
            for encabezado in originales
            if encabezado != encabezado_indice
        }
        coincidencias: list[tuple[int, str]] = []
        for posicion, linea in enumerate(lineas):
            clave_linea = cls._normalizar_titulo(linea)
            candidatos = [
                (clave, encabezado)
                for clave, encabezado in titulos.items()
                if clave and clave_linea.startswith(clave)
            ]
            numero_linea = cls._numero_seccion(linea)
            if len(candidatos) == 0 and numero_linea is not None:
                candidatos = [
                    (numero_linea, encabezado)
                    for encabezado in originales
                    if (
                        encabezado != encabezado_indice
                        and cls._numero_seccion(encabezado) == numero_linea
                    )
                ]
            if len(candidatos) == 1:
                coincidencias.append((posicion, candidatos[0][1]))
        if len(coincidencias) < 2:
            return

        # Cada entrada reconocida arrastra sus líneas intermedias hasta la siguiente
        # entrada. Esto mantiene junto con la sección las entradas no configuradas
        # que pertenecen a su rango, por ejemplo subsecciones del índice.
        grupos: dict[str, list[str]] = {}
        for indice, (posicion, encabezado) in enumerate(coincidencias):
            siguiente = (
                coincidencias[indice + 1][0]
                if indice + 1 < len(coincidencias)
                else posicion + 1
            )
            grupos[encabezado] = lineas[posicion:siguiente]

        presentes = set(grupos)
        secuencia = [
            encabezado
            for encabezado in orden_nuevo
            if encabezado in presentes
        ]
        segmentos = []
        for encabezado in secuencia:
            segmento = list(grupos[encabezado])
            entrada_original = segmento[0]
            pagina = re.search(r'(\s+\d+\s*)$', entrada_original.rstrip('\r\n'))
            final_linea = re.search(r'(\r\n|\n)$', entrada_original)
            prefijo = re.match(r'^([-*+]\s+)', entrada_original)
            segmento[0] = (
                (prefijo.group(1) if prefijo else '')
                + cls._encabezado_sin_markdown(
                    nuevos_encabezados[encabezado]
                )
                + (pagina.group(1) if pagina else '')
                + (final_linea.group(1) if final_linea else '')
            )
            segmentos.extend(segmento)

        inicio = coincidencias[0][0]
        fin = coincidencias[-1][0] + 1
        bloques[encabezado_indice] = [
            *lineas[:inicio],
            *segmentos,
            *lineas[fin:],
        ]

    def generar(
        self,
        contenido: str,
        configuracion: dict[str, Any],
        categoria: str,
    ) -> str:
        """Genera la variante de una categoría reubicando secciones completas.

        "correcto" devuelve el texto original. "incorrecto" interpreta la lista
        del campo JSON "incorrecta" como la nueva secuencia de bloques. Cada
        bloque conserva su contenido, y su encabezado recibe la numeración
        correspondiente a la nueva posición.
        """

        if categoria not in INDICES_VALUES:
            raise ValueError(f'Categoría de índices no permitida: {categoria!r}.')

        lineas = contenido.splitlines(keepends=True)
        posiciones = self._posiciones(lineas, configuracion)
        if categoria == configuracion['categoria_original']:
            return contenido

        orden_nuevo = configuracion[INDICES_VARIANT_FIELDS[categoria]]
        if len(orden_nuevo) != len(posiciones):
            raise ValueError(
                f'{categoria} debe tener el mismo número de encabezados que original.'
            )

        originales = configuracion['original']
        # "incorrecta" es una permutación de "original". Sus números o títulos
        # originales permiten encontrar qué bloque se mueve; no representan los
        # números definitivos de la salida.
        if set(orden_nuevo) != set(originales):
            raise ValueError(
                f'{INDICES_VARIANT_FIELDS[categoria]} debe ser una permutación '
                'de original.'
            )

        # "original" define explícitamente los delimitadores. Un bloque comienza
        # en uno de sus encabezados y termina justo antes del siguiente elemento.
        # No se busca otro encabezado equivalente fuera de la lista, porque podría
        # ser una subsección o un título interno que debe viajar con el bloque.
        bloques = {}
        limites = [*posiciones, len(lineas)]
        for indice, encabezado in enumerate(originales):
            bloques[encabezado] = lineas[limites[indice]:limites[indice + 1]]

        nuevos_encabezados = {
            encabezado: self._renumerar_encabezado(encabezado, destino)
            for destino, encabezado in zip(originales, orden_nuevo)
        }
        self._reordenar_indices(
            bloques,
            originales,
            orden_nuevo,
            nuevos_encabezados,
        )

        intervalo_inicio = posiciones[0]
        intervalo_fin = len(lineas)
        bloques_movidos = []
        for destino, encabezado in zip(originales, orden_nuevo):
            bloque = self._renumerar_bloque(
                bloques[encabezado],
                encabezado,
                destino,
            )
            bloques_movidos.extend(bloque)

        generado = ''.join([
            *lineas[:intervalo_inicio],
            *bloques_movidos,
            *lineas[intervalo_fin:],
        ])
        return self._actualizar_referencias(
            generado,
            list(zip(originales, (nuevos_encabezados[x] for x in originales))),
        )
