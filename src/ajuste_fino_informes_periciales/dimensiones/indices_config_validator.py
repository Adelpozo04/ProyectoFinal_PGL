"""Validación específica de la configuración de índices."""

from typing import Any

from ..core import ConfigValidator
from .indices_data import (
    INDICES_CONFIG_FIELDS,
    INDICES_VALUES,
    INDICES_VARIANT_FIELDS,
)


class IndicesConfigValidator(ConfigValidator):
    """Valida secuencias de encabezados usadas para variar la estructura."""

    def __init__(self) -> None:
        """Declara los campos del bloque JSON admitidos para la dimensión.

        El contrato diferencia las categorías de evaluación ``correcto`` e
        ``incorrecto`` de los campos de contenido ``correcta`` e ``incorrecta``.
        """

        super().__init__(
            campos_requeridos=('categoria_original', 'original'),
            campos_permitidos=INDICES_CONFIG_FIELDS,
        )

    @staticmethod
    def _normalizar_encabezados(
        valor: Any,
        campo: str,
        permitir_vacio: bool = False,
    ) -> list[str]:
        """Valida y normaliza una lista de encabezados del documento.

        Elimina espacios exteriores y admite tanto encabezados Markdown como títulos
        textuales extraídos de PDF. La lista puede estar vacía únicamente para el
        campo correspondiente a la categoría original del documento.
        """

        if not isinstance(valor, list) or (
            not permitir_vacio and not valor
        ):
            raise ValueError(f'{campo} debe ser una lista no vacía.')
        if not all(isinstance(encabezado, str) for encabezado in valor):
            raise ValueError(f'{campo} debe contener solo texto.')

        encabezados = [encabezado.strip() for encabezado in valor]
        if any(not encabezado for encabezado in encabezados):
            raise ValueError(f'{campo} debe contener encabezados no vacíos.')
        return encabezados

    def validar(self, datos: Any) -> dict:
        """Valida y devuelve una copia utilizable por el generador.

        Comprueba la categoría original, normaliza los encabezados y exige la
        variante de generación no original. Conserva los nombres "correcta" e
        "incorrecta" para que el generador pueda seleccionar el contenido del JSON.
        """

        configuracion = super().validar(datos)
        categoria_original = configuracion['categoria_original']
        if categoria_original not in INDICES_VALUES:
            raise ValueError(
                f'categoria_original no permitida: {categoria_original!r}.'
            )

        original = self._normalizar_encabezados(
            configuracion['original'],
            'original',
        )
        if len(set(original)) != len(original):
            raise ValueError('original no puede contener encabezados repetidos.')
        configuracion['original'] = original

        variantes_requeridas = {
            INDICES_VARIANT_FIELDS[categoria]
            for categoria in INDICES_VALUES
            if categoria != categoria_original
        }
        ausentes = variantes_requeridas - set(configuracion)
        if ausentes:
            raise ValueError(
                f'Faltan variantes requeridas: {", ".join(sorted(ausentes))}.'
            )

        for categoria in INDICES_VALUES:
            campo = INDICES_VARIANT_FIELDS[categoria]
            if campo not in configuracion:
                continue
            variante = self._normalizar_encabezados(
                configuracion[campo],
                campo,
                permitir_vacio=categoria == categoria_original,
            )
            if variante and len(variante) != len(original):
                raise ValueError(
                    f'{categoria} debe contener {len(original)} encabezados.'
                )
            if variante and set(variante) != set(original):
                raise ValueError(f'{campo} debe ser una permutación de original.')
            configuracion[campo] = variante

        return configuracion
