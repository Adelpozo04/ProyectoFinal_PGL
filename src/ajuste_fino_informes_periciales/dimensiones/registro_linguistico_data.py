
"""Datos invariables del contrato de la dimensión de registro lingüístico."""

REGISTRO_LINGUISTICO_DIMENSION_ID = 'registro_linguistico'

REGISTRO_LINGUISTICO_VALUES = (
    'correcto',
    'incorrecto',
    'no se puede determinar',
)

REGISTRO_LINGUISTICO_BASE_FIELDS = (
    'categoria_original',
    'variantes',
)

REGISTRO_LINGUISTICO_CONFIG_FIELDS = REGISTRO_LINGUISTICO_BASE_FIELDS

REGISTRO_LINGUISTICO_VARIANT_FIELDS = (
    'id',
    'categoria',
    'texto_original',
    'texto_modificado',
)
