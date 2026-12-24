"""Contrato JSON de salida para las dimensiones activas."""

import json

from ..core import DimensionHandler


class FormatoSalida:
    """Construye y valida la respuesta JSON de un conjunto de dimensiones.

    La clase obtiene la identidad y las categorías exclusivamente de los
    ``DimensionSpec`` de los handlers recibidos. De esta forma, el formato que
    se muestra al modelo y la validación que se aplica a su respuesta utilizan
    exactamente el mismo contrato.

    Por ejemplo, si hay dos dimensiones activas, el modelo recibe un ejemplo de
    salida como ``{"conclusion": "correcto", "fechas": "incorrecto"}``.

    Args:
        dimensiones: handlers cuyas dimensiones deben aparecer en la respuesta.
            El orden recibido se conserva en las claves y en el ejemplo.

    Raises:
        ValueError: si no se proporciona ninguna dimensión o hay ids repetidos.
    """

    def __init__(self, dimensiones: list[DimensionHandler]):
        if not dimensiones:
            raise ValueError('Debe indicarse al menos una dimensión.')
        if len({dimension.spec.id for dimension in dimensiones}) != len(dimensiones):
            raise ValueError('No se pueden usar dimensiones repetidas.')
        self.dimensiones = dimensiones

    def obtener_formato_salida(self) -> dict:
        """Devuelve el contrato estructurado utilizado por el código.

        Para una dimensión, ``valores_permitidos`` es una lista. Para varias,
        es un diccionario indexado por el id de cada dimensión, de modo que
        cada categoría queda asociada inequívocamente a su dimensión. Este
        objeto no se envía directamente al modelo, porque sus campos describen
        el contrato en vez de representar la respuesta final.
        """
        claves = [dimension.spec.id for dimension in self.dimensiones]
        if len(self.dimensiones) == 1:
            valores: list | dict = list(
                self.dimensiones[0].spec.valores_permitidos
            )
        else:
            valores = {
                dimension.spec.id: list(dimension.spec.valores_permitidos)
                for dimension in self.dimensiones
            }
        # Ejemplo solicitado al modelo con una clave y un valor por dimensión.
        ejemplo = {
            dimension.spec.id: dimension.spec.valores_permitidos[0]
            for dimension in self.dimensiones
        }
        restricciones = (
            'Devolver únicamente el JSON, sin explicaciones, evidencias ni otros campos.'
            if len(self.dimensiones) == 1
            else (
                'Devolver únicamente el JSON, con una clave por dimensión, '
                'sin explicaciones, evidencias ni otros campos.'
            )
        )
        return {
            'tipo': 'JSON',
            'claves_permitidas': claves,
            'valores_permitidos': valores,
            'ejemplo': ejemplo,
            'restricciones': restricciones,
        }

    def obtener_instrucciones_salida(self) -> str:
        """Construye instrucciones inequívocas para la respuesta del modelo.

        La descripción se entrega como texto plano para que el modelo no confunda
        un esquema con el objeto JSON final. La muestra contiene únicamente las
        claves que deben aparecer en la respuesta.
        """

        ejemplo = {
            dimension.spec.id: dimension.spec.valores_permitidos[0]
            for dimension in self.dimensiones
        }
        valores_permitidos = '\n'.join(
            f'- {dimension.spec.id}: '
            f'{", ".join(dimension.spec.valores_permitidos)}'
            for dimension in self.dimensiones
        )
        return (
            'Devuelve exactamente un objeto JSON con una clave por dimensión.\n\n'
            'Estructura final requerida:\n'
            f'{json.dumps(ejemplo, ensure_ascii=False)}\n\n'
            'Decisiones permitidas:\n'
            f'{valores_permitidos}\n\n'
            'Sustituye los valores mostrados por tus decisiones sobre el informe. '
            'No devuelvas estas instrucciones, un esquema, listas de claves, '
            'metadatos, objetivos, criterios ni texto adicional. La respuesta '
            'completa debe contener solamente el objeto JSON final.'
        )

    def validar_salida(self, texto: str) -> dict:
        """Valida y devuelve la respuesta JSON producida por el modelo.

        Se exige un objeto JSON con exactamente una clave por dimensión y un
        valor incluido en las categorías de su ``DimensionSpec``. También se
        acepta un bloque cerrado con triple backtick.

        Raises:
            json.JSONDecodeError: si el texto no contiene JSON válido.
            ValueError: si la estructura, las claves o algún valor no cumplen
                el contrato.
        """
        limpio = texto.strip()
        if limpio.startswith('```'):
            lineas = limpio.splitlines()
            if len(lineas) < 3 or lineas[-1].strip() != '```':
                raise ValueError('El bloque de código JSON no está cerrado.')
            limpio = '\n'.join(lineas[1:-1]).strip()
        resultado = json.loads(limpio)
        claves = {dimension.spec.id for dimension in self.dimensiones}
        if not isinstance(resultado, dict) or set(resultado) != claves:
            raise ValueError(
                f'La salida debe contener exactamente las claves {sorted(claves)!r}.'
            )
        for dimension in self.dimensiones:
            if resultado[dimension.spec.id] not in dimension.spec.valores_permitidos:
                raise ValueError(
                    f'Valor no permitido para {dimension.spec.id}: '
                    f'{resultado[dimension.spec.id]!r}'
                )
        return resultado
