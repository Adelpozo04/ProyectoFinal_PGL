"""Datos invariables del contrato de la dimensión de conclusiones."""

CONCLUSION_DIMENSION_ID = 'conclusion'

CONCLUSION_VALUES = (
    'correcto',
    'incorrecto',
    'no se puede determinar',
)

CONCLUSION_BASE_FIELDS = (
    'inicio',
    'fin',
    'categoria_original',
)

CONCLUSION_CONFIG_FIELDS = (
    *CONCLUSION_BASE_FIELDS,
    *CONCLUSION_VALUES,
    'original',
)
