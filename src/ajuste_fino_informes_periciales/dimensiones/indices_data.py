"""Datos invariables del contrato de la dimensión de índices."""

INDICES_DIMENSION_ID = 'indices'

INDICES_VALUES = (
    'correcto',
    'incorrecto',
)

INDICES_VARIANT_FIELDS = {
    'correcto': 'correcta',
    'incorrecto': 'incorrecta',
}

INDICES_CONFIG_FIELDS = (
    'categoria_original',
    *INDICES_VARIANT_FIELDS.values(),
    'original',
)
