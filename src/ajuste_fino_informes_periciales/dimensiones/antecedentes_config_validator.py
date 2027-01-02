
"""Validación específica de la configuración de antecedentes."""

from typing import Any

from ..core import ConfigValidator
from .antecedentes_data import (
    ANTECEDENTES_BASE_FIELDS,
    ANTECEDENTES_CONFIG_FIELDS,
    ANTECEDENTES_VALUES,
)


class AntecedentesConfigValidator(ConfigValidator):
    """Valida las reglas específicas de la dimensión de antecedentes."""

    def __init__(self) -> None:
        """Declara los campos admitidos en la configuración."""

        super().__init__(
            campos_requeridos=ANTECEDENTES_BASE_FIELDS,
            campos_permitidos=ANTECEDENTES_CONFIG_FIELDS,
        )

    def validar(self, datos: Any) -> dict:
        """Valida y normaliza una configuración de antecedentes."""

        configuracion = super().validar(datos)

        # Se admiten listas de un elemento, el formato de las dimensiones multibloque.
        for campo in ('inicio', 'fin'):
            valor = configuracion[campo]
            if isinstance(valor, list) and len(valor) == 1:
                configuracion[campo] = valor[0]

        inicio = configuracion['inicio']
        if not isinstance(inicio, str) or not inicio.strip():
            raise ValueError('inicio debe ser un texto no vacío.')

        fin = configuracion['fin']
        if fin is not None and not isinstance(fin, str):
            raise ValueError('fin debe ser un texto o None.')

        categoria_original = configuracion['categoria_original']
        if (
            not isinstance(categoria_original, str)
            or categoria_original not in ANTECEDENTES_VALUES
        ):
            raise ValueError(
                f'categoria_original no permitida: {categoria_original!r}.'
            )

        categorias_alternativas = (
            set(ANTECEDENTES_VALUES) - {categoria_original}
        )
        faltantes = categorias_alternativas - set(configuracion)

        if faltantes:
            raise ValueError(
                'Faltan textos para las categorías alternativas: '
                f'{", ".join(sorted(faltantes))}.'
            )

        for campo in (*ANTECEDENTES_VALUES, 'original'):
            if campo not in configuracion:
                continue

            valor = configuracion[campo]

            if isinstance(valor, list):
                if not all(isinstance(linea, str) for linea in valor):
                    raise ValueError(
                        f'{campo} debe contener únicamente cadenas de texto.'
                    )
                valor = '\n'.join(valor)

            if not isinstance(valor, str):
                raise ValueError(
                    f'{campo} debe ser una cadena de texto o una lista de líneas.'
                )

            if (
                campo not in ('original', categoria_original)
                and not valor.strip()
            ):
                raise ValueError(
                    f'{campo} debe contener el texto alternativo de antecedentes.'
                )

            configuracion[campo] = valor

        return configuracion
