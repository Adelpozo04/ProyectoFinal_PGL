
"""Datos invariables del contrato de la dimensión de antecedentes."""

ANTECEDENTES_DIMENSION_ID = 'antecedentes'

ANTECEDENTES_VALUES = (
    'correcto',
    'incorrecto',
    'no se puede determinar',
)

ANTECEDENTES_BASE_FIELDS = (
    'inicio',
    'fin',
    'categoria_original',
)

ANTECEDENTES_CONFIG_FIELDS = (
    *ANTECEDENTES_BASE_FIELDS,
    *ANTECEDENTES_VALUES,
    'original',
)
