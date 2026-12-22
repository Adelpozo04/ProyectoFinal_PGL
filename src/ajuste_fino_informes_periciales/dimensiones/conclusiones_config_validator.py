"""Validación específica de la configuración de conclusiones."""

from typing import Any

from ..core import ConfigValidator
from .conclusiones_data import (
    CONCLUSION_BASE_FIELDS,
    CONCLUSION_CONFIG_FIELDS,
    CONCLUSION_VALUES,
)


class ConclusionConfigValidator(ConfigValidator):
    """Valida las reglas semánticas propias de la dimensión de conclusiones.

    ``ConfigValidator`` solo comprueba que el objeto es un diccionario y que contiene
    los campos requeridos sin conocer su significado. Esta subclase añade el contrato
    real de conclusiones: categorías permitidas, delimitadores de texto, variantes
    obligatorias, normalización de listas de líneas y reglas para campos vacíos.

    La subclase es necesaria porque esas condiciones no son generales para otras
    dimensiones. Por ejemplo, fechas o índices tendrán campos y relaciones diferentes.
    """

    def __init__(self) -> None:
        """Declara los campos permitidos en la configuración de conclusiones."""

        super().__init__(
            campos_requeridos=CONCLUSION_BASE_FIELDS,
            campos_permitidos=CONCLUSION_CONFIG_FIELDS,
        )

    def validar(self, datos: Any) -> dict:
        """Devuelve una copia normalizada o señala la regla incumplida."""

        configuracion = super().validar(datos)
        categoria_original = configuracion['categoria_original']
        if categoria_original not in CONCLUSION_VALUES:
            raise ValueError(
                f'categoria_original no permitida: {categoria_original!r}.'
            )
        if (
            not isinstance(configuracion['inicio'], str)
            or not configuracion['inicio'].strip()
        ):
            raise ValueError('inicio debe ser texto no vacío.')
        if configuracion['fin'] is not None and not isinstance(
            configuracion['fin'], str
        ):
            raise ValueError('fin debe ser texto o null.')

        variantes_requeridas = {
            categoria
            for categoria in CONCLUSION_VALUES
            if categoria != categoria_original
        }
        ausentes = variantes_requeridas - set(configuracion)
        if ausentes:
            raise ValueError(
                f'Faltan variantes requeridas: {", ".join(sorted(ausentes))}.'
            )

        for clave in (*CONCLUSION_VALUES, 'original'):
            if clave not in configuracion:
                continue
            texto = configuracion[clave]
            if isinstance(texto, list) and all(
                isinstance(linea, str) for linea in texto
            ):
                texto = '\n'.join(texto)
                configuracion[clave] = texto

            puede_estar_vacio = (
                clave == 'original' or clave == categoria_original
            )
            if not isinstance(texto, str) or (
                not puede_estar_vacio and not texto.strip()
            ):
                raise ValueError(f'{clave} debe ser texto no vacío.')

        return configuracion
