
"""Validación específica de la configuración de antecedentes."""

from typing import Any

from ..core import ConfigValidator
from .antecedentes_data import (
    ANTECEDENTES_BASE_FIELDS,
    ANTECEDENTES_CONFIG_FIELDS,
    ANTECEDENTES_ERROR_TYPES,
    ANTECEDENTES_LOCATION_FIELDS,
    ANTECEDENTES_VALUES,
    ANTECEDENTES_VARIANT_FIELDS,
)


class AntecedentesConfigValidator(ConfigValidator):
    """Valida las reglas específicas de la dimensión de antecedentes."""

    def __init__(self) -> None:
        """Declara los campos admitidos en la configuración."""

        super().__init__(
            campos_requeridos=ANTECEDENTES_BASE_FIELDS,
            campos_permitidos=ANTECEDENTES_CONFIG_FIELDS,
        )

    @staticmethod
    def _validar_ubicacion(ubicacion: Any) -> dict:
        """Valida el apartado y las anclas de localización."""

        if not isinstance(ubicacion, dict):
            raise ValueError('ubicacion debe ser un objeto JSON.')

        ausentes = set(ANTECEDENTES_LOCATION_FIELDS) - set(ubicacion)
        desconocidos = set(ubicacion) - set(ANTECEDENTES_LOCATION_FIELDS)

        if ausentes:
            raise ValueError(
                f'Faltan campos de ubicacion: {", ".join(sorted(ausentes))}.'
            )

        if desconocidos:
            raise ValueError(
                f'Campos de ubicacion no permitidos: '
                f'{", ".join(sorted(desconocidos))}.'
            )

        apartado = ubicacion['apartado']
        if not isinstance(apartado, str) or not apartado.strip():
            raise ValueError('apartado debe ser texto no vacío.')

        for campo in ('texto_anterior', 'texto_posterior'):
            if not isinstance(ubicacion[campo], str):
                raise ValueError(f'{campo} debe ser una cadena de texto.')

        if not (
            ubicacion['texto_anterior'].strip()
            or ubicacion['texto_posterior'].strip()
        ):
            raise ValueError(
                'Debe proporcionarse al menos una de las dos anclas de texto.'
            )

        return dict(ubicacion)

    @staticmethod
    def _validar_variante(variante: Any) -> dict:
        """Valida una modificación independiente."""

        if not isinstance(variante, dict):
            raise ValueError('Cada variante debe ser un objeto JSON.')

        ausentes = set(ANTECEDENTES_VARIANT_FIELDS) - set(variante)
        desconocidos = set(variante) - set(ANTECEDENTES_VARIANT_FIELDS)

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
        if not isinstance(categoria, str) or categoria not in ANTECEDENTES_VALUES:
            raise ValueError(f'Categoria no permitida: {categoria!r}.')

        tipo_error = resultado['tipo_error']
        if (
            not isinstance(tipo_error, str)
            or tipo_error not in ANTECEDENTES_ERROR_TYPES
        ):
            raise ValueError(f'Tipo de error no permitido: {tipo_error!r}.')

        if tipo_error == 'informacion_insuficiente':
            if categoria != 'no se puede determinar':
                raise ValueError(
                    'informacion_insuficiente debe tener la categoría '
                    "'no se puede determinar'."
                )
        elif categoria != 'incorrecto':
            raise ValueError(
                f'El tipo de error {tipo_error!r} debe tener la categoría '
                "'incorrecto'."
            )

        resultado['ubicacion'] = AntecedentesConfigValidator._validar_ubicacion(
            resultado['ubicacion']
        )

        texto_original = resultado['texto_original']
        if not isinstance(texto_original, str) or not texto_original.strip():
            raise ValueError('texto_original debe ser texto no vacío.')

        if not isinstance(resultado['texto_modificado'], str):
            raise ValueError('texto_modificado debe ser una cadena de texto.')

        justificacion = resultado['justificacion']
        if not isinstance(justificacion, str) or not justificacion.strip():
            raise ValueError('justificacion debe ser texto no vacío.')

        return resultado

    def validar(self, datos: Any) -> dict:
        """Valida y devuelve una configuración normalizada."""

        configuracion = super().validar(datos)

        categoria_original = configuracion['categoria_original']
        if (
            not isinstance(categoria_original, str)
            or categoria_original not in ANTECEDENTES_VALUES
        ):
            raise ValueError(
                f'categoria_original no permitida: {categoria_original!r}.'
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
