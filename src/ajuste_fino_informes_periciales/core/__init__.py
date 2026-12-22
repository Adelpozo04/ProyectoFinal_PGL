"""Contratos base compartidos por todas las dimensiones de generación.

Las clases de este paquete no contienen reglas específicas de conclusiones, fechas u
otras dimensiones. Su objetivo es definir el vocabulario común que conectará:

- ``DimensionSpec``: identidad y categorías de una dimensión;
- ``ConfigValidator``: validación estructural y extensible de su configuración;
- ``SinteticGenerator``: interfaz para producir una variante de texto;
- ``DimensionHandler``: agrupación de las capacidades disponibles para una dimensión.

El manager de generación puede trabajar únicamente con estas interfaces sin conocer
qué dimensión concreta está procesando.
"""

from .config_validator import ConfigValidator
from .dimension_handler import DimensionHandler
from .dimension_spec import DimensionSpec
from .prompt_constructor import PromptConstructor
from .sintetic_generator import SinteticGenerator

__all__ = [
    'ConfigValidator',
    'DimensionHandler',
    'DimensionSpec',
    'PromptConstructor',
    'SinteticGenerator',
]
