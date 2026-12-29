
"""Validación específica de la configuración de registro lingüístico."""

from typing import Any

from ..core import ConfigValidator
from .registro_linguistico_data import (
    REGISTRO_LINGUISTICO_BASE_FIELDS,
    REGISTRO_LINGUISTICO_CONFIG_FIELDS,
    REGISTRO_LINGUISTICO_VALUES,
    REGISTRO_LINGUISTICO_VARIANT_FIELDS,
)


class RegistroLinguisticoConfigValidator(ConfigValidator):
    """Valida las reglas específicas de la dimensión de registro lingüístico."""

    def __init__(self) -> None:
        """Declara los campos admitidos en la configuración."""

        super().__init__(
            campos_requeridos=REGISTRO_LINGUISTICO_BASE_FIELDS,
            campos_permitidos=REGISTRO_LINGUISTICO_CONFIG_FIELDS,
        )

    @staticmethod
    def _validar_variante(variante: Any) -> dict:
        """Valida una modificación independiente del informe."""

        if not isinstance(variante, dict):
            raise ValueError('Cada variante debe ser un objeto JSON.')

        ausentes = set(REGISTRO_LINGUISTICO_VARIANT_FIELDS) - set(variante)
        desconocidos = set(variante) - set(REGISTRO_LINGUISTICO_VARIANT_FIELDS)

        if ausentes:
            raise ValueError(
                f'Faltan campos de variante: {", ".join(sorted(ausentes))}.'
            )

        if desconocidos:
            raise ValueError(
                f'Campos de variante no permitidos: '
                f'{", ".join(sorted(desconocidos))}.'
            )

        resultado = dict(variante)

        identificador = resultado['id']
        if not isinstance(identificador, str) or not identificador.strip():
            raise ValueError('id debe ser texto no vacío.')

        categoria = resultado['categoria']
        if (
            not isinstance(categoria, str)
            or categoria not in REGISTRO_LINGUISTICO_VALUES
        ):
            raise ValueError(f'Categoría no permitida: {categoria!r}.')

        if categoria != 'incorrecto':
            raise ValueError(
                'Las variantes de registro lingüístico deben tener '
                "la categoría 'incorrecto'."
            )

        texto_original = resultado['texto_original']
        if not isinstance(texto_original, str) or not texto_original.strip():
            raise ValueError('texto_original debe ser texto no vacío.')

        texto_modificado = resultado['texto_modificado']
        if not isinstance(texto_modificado, str) or not texto_modificado.strip():
            raise ValueError('texto_modificado debe ser texto no vacío.')

        if texto_original == texto_modificado:
            raise ValueError(
                'texto_original y texto_modificado deben ser diferentes.'
            )

        return resultado

    def validar(self, datos: Any) -> dict:
        """Valida y devuelve una configuración normalizada."""

        configuracion = super().validar(datos)

        categoria_original = configuracion['categoria_original']
        if (
            not isinstance(categoria_original, str)
            or categoria_original != 'correcto'
        ):
            raise ValueError(
                "categoria_original debe ser 'correcto'."
            )

        variantes = configuracion['variantes']
        if not isinstance(variantes, list) or not variantes:
            raise ValueError('variantes debe ser una lista no vacía.')

        variantes_validadas = []
        identificadores = set()

        for variante in variantes:
            variante_validada = self._validar_variante(variante)
            identificador = variante_validada['id']

            if identificador in identificadores:
                raise ValueError(
                    f'Identificador de variante duplicado: {identificador!r}.'
                )

            identificadores.add(identificador)
            variantes_validadas.append(variante_validada)

        configuracion['variantes'] = variantes_validadas

        return configuracion
