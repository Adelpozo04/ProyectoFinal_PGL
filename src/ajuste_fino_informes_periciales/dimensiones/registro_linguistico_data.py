
"""Datos invariables del contrato de la dimensión de registro lingüístico."""

REGISTRO_LINGUISTICO_DIMENSION_ID = 'registro_linguistico'

REGISTRO_LINGUISTICO_VALUES = (
    'correcto',
    'incorrecto',
)

REGISTRO_LINGUISTICO_BASE_FIELDS = (
    'inicio',
    'fin',
    'categoria_original',
)

REGISTRO_LINGUISTICO_CONFIG_FIELDS = (
    *REGISTRO_LINGUISTICO_BASE_FIELDS,
    *REGISTRO_LINGUISTICO_VALUES,
    'original',
)
