"""Validación específica de la configuración de fechas."""

from typing import Any

from ..core import ConfigValidator
from .fechas_data import (
    FECHAS_BASE_FIELDS,
    FECHAS_CONFIG_FIELDS,
    FECHAS_VALUES,
)

class FechasConfigValidator(ConfigValidator):

    """Valida las reglas semánticas propias de la dimensión de fechas."""

    def __init__(self) -> None:
        """Declara los campos permitidos en la configuración de fechas."""

        super().__init__(
            campos_requeridos=FECHAS_BASE_FIELDS, 
            campos_permitidos=FECHAS_CONFIG_FIELDS
        )

    def validar(self, datos: Any) -> dict:
        """Devuelve una copia normalizada o señala la regla incumplida."""

        configuracion = super().validar(datos) #Habra que iterar sobre estos campos para sacar cada dato por separado

        categoria_original = configuracion['categoria_original']
        if categoria_original not in FECHAS_VALUES:
            raise ValueError(f'categoria_original no permitida: {categoria_original!r}.')

        if not isinstance(configuracion['inicio'], list):
            raise ValueError("'inicio' debe ser una lista de textos")

        for data in configuracion['inicio']:
            if data is None or not isinstance(data, str):
                raise ValueError("Todos los elementos de 'inicio' deben ser textos")
            
        if not isinstance(configuracion['fin'], list):
            raise ValueError("'fin' debe ser una lista de textos")

        for data in configuracion['fin']:
            if data is None or not isinstance(data, str):
                raise ValueError("Todos los elementos de 'fin' deben ser textos")

        if len(configuracion['inicio']) != len(configuracion['fin']):
            raise ValueError('Inicio y fin deben tener el mismo numero de instancias')

        variantes_requeridas = {
            categoria
            for categoria in FECHAS_VALUES
            if categoria != categoria_original
        }

        ausentes = variantes_requeridas - set(configuracion)

        if ausentes:
            raise ValueError(f'Faltan variantes requeridas: {", ".join(sorted(ausentes))}.')

        for clave in (*FECHAS_VALUES, 'original'):

            if clave not in configuracion:
                continue

            for data in configuracion[clave]:
                texto = data

                if isinstance(texto, list) and all(isinstance(linea, str) for linea in texto):
                    texto = '\n'.join(texto)
                    data = texto

                puede_estar_vacio = (
                    clave == 'original' or clave == categoria_original
                )

                if not isinstance(texto, str) or (not puede_estar_vacio and not texto.strip()):
                    raise ValueError(f'{clave} debe ser texto no vacío.')

                if ((len(configuracion[clave]) != len(configuracion['fin'])) or (len(configuracion[clave]) != len(configuracion['inicio']))) or (not puede_estar_vacio and not texto.strip()):
                    raise ValueError(f'{clave} debe tener el mismo numero de instancias que inicio o fin')

        return configuracion


    