
"""Validación específica de la configuración de registro lingüístico."""

from typing import Any

from ..core import ConfigValidator
from .registro_linguistico_data import (
    REGISTRO_LINGUISTICO_BASE_FIELDS,
    REGISTRO_LINGUISTICO_CONFIG_FIELDS,
    REGISTRO_LINGUISTICO_VALUES,
)


class RegistroLinguisticoConfigValidator(ConfigValidator):
    """Valida las reglas específicas de la dimensión de registro lingüístico."""

    def __init__(self) -> None:
        """Declara los campos admitidos en la configuración."""

        super().__init__(
            campos_requeridos=REGISTRO_LINGUISTICO_BASE_FIELDS,
            campos_permitidos=REGISTRO_LINGUISTICO_CONFIG_FIELDS,
        )

    def validar(self, datos: Any) -> dict:
        """Valida y devuelve una configuración normalizada."""

        configuracion = super().validar(datos)

        categoria_original = configuracion['categoria_original']
        if (
            not isinstance(categoria_original, str)
            or categoria_original not in REGISTRO_LINGUISTICO_VALUES
        ):
            raise ValueError(
                f'categoria_original no permitida: {categoria_original!r}.'
            )

        inicios = configuracion['inicio']
        finales = configuracion['fin']

        if not isinstance(inicios, list) or not inicios:
            raise ValueError('inicio debe ser una lista no vacía.')

        if not isinstance(finales, list):
            raise ValueError('fin debe ser una lista.')

        if len(inicios) != len(finales):
            raise ValueError(
                'inicio y fin deben contener el mismo número de elementos.'
            )

        for inicio in inicios:
            if not isinstance(inicio, str) or not inicio.strip():
                raise ValueError(
                    'Cada elemento de inicio debe ser texto no vacío.'
                )

        for fin in finales:
            if fin is not None and (
                not isinstance(fin, str) or not fin.strip()
            ):
                raise ValueError(
                    'Cada elemento de fin debe ser texto no vacío o None.'
                )

        numero_bloques = len(inicios)

        for campo in (*REGISTRO_LINGUISTICO_VALUES, 'original'):
            if campo not in configuracion:
                continue

            textos = configuracion[campo]

            if not isinstance(textos, list):
                raise ValueError(f'{campo} debe ser una lista.')

            if campo == categoria_original and not textos:
                continue

            if len(textos) != numero_bloques:
                raise ValueError(
                    f'{campo} debe contener {numero_bloques} elementos '
                    'para corresponder con los bloques delimitados.'
                )

            for indice, texto in enumerate(textos):
                if not isinstance(texto, str):
                    raise ValueError(
                        f'El elemento {indice} de {campo} debe ser texto.'
                    )

                if campo != categoria_original and not texto.strip():
                    raise ValueError(
                        f'El elemento {indice} de {campo} no puede estar vacío.'
                    )

        categorias_alternativas = (
            set(REGISTRO_LINGUISTICO_VALUES) - {categoria_original}
        )

        for categoria in categorias_alternativas:
            if categoria not in configuracion:
                raise ValueError(
                    f'Falta la lista de textos para la categoría {categoria!r}.'
                )

        return configuracion
