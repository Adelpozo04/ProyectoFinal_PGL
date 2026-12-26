"""Datos invariables del contrato de la dimensión de fechas."""

FECHA_DIMENSION_ID = 'fechas'

FECHAS_VALUES = (
    'correcto',
    'incorrecto'
)

FECHAS_BASE_FIELDS = (
    'inicio',
    'fin',
    'categoria_original',
)

FECHAS_CONFIG_FIELDS = (
    *FECHAS_BASE_FIELDS,
    *FECHAS_VALUES,
    'original',
)