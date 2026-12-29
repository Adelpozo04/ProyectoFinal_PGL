
"""Datos invariables del contrato de la dimensión de antecedentes."""

ANTECEDENTES_DIMENSION_ID = 'antecedentes'

ANTECEDENTES_VALUES = (
    'correcto',
    'incorrecto',
    'no se puede determinar',
)

ANTECEDENTES_ERROR_TYPES = (
    'omision_relevante',
    'invencion_antecedentes',
    'atribucion_incorrecta',
    'distorsion',
    'contradiccion',
    'informacion_insuficiente',
)

ANTECEDENTES_BASE_FIELDS = (
    'categoria_original',
    'variantes',
)

ANTECEDENTES_CONFIG_FIELDS = ANTECEDENTES_BASE_FIELDS

ANTECEDENTES_VARIANT_FIELDS = (
    'id',
    'categoria',
    'tipo_error',
    'ubicacion',
    'texto_original',
    'texto_modificado',
    'justificacion',
)

ANTECEDENTES_LOCATION_FIELDS = (
    'apartado',
    'texto_anterior',
    'texto_posterior',
)
