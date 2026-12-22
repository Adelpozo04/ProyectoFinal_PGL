"""Composición de las capacidades disponibles para una dimensión."""

from dataclasses import dataclass

from .config_validator import ConfigValidator
from .dimension_spec import DimensionSpec
from .prompt_constructor import PromptConstructor
from .sintetic_generator import SinteticGenerator


@dataclass
class DimensionHandler:
    """Agrupa el contrato, validador y generador de una dimensión.

    El handler no contiene lógica de orquestación ni una implementación obligatoria
    para todo. Actúa como registro compacto de las piezas que componen una dimensión:

    - ``spec`` identifica la dimensión y declara sus categorías;
    - ``config_validator`` comprueba el bloque JSON antes de generar;
    - ``variant_generator`` crea variantes si la dimensión soporta generación.
    - ``prompt_constructor`` aporta el YAML usado para evaluar la dimensión.

    Esta composición permite que una dimensión sencilla reutilice implementaciones
    genéricas y que otra aporte clases especializadas sin cambiar el código del
    manager. ``variant_generator`` es opcional de forma explícita: ``None`` significa
    que la dimensión se conoce pero no puede participar todavía en generación
    sintética. No se deben usar implementaciones vacías para representar esa ausencia.

    El handler es mutable como contenedor de dependencias, porque puede construirse y
    cablearse durante el arranque de la aplicación. Los elementos que debe mantener
    estables —identificador y categorías— están protegidos por el
    :class:`DimensionSpec` inmutable.

    Ejemplo conceptual:
        handler = DimensionHandler(
            spec=spec_conclusiones,
            config_validator=ConclusionConfigValidator(),
            variant_generator=ConclusionSinteticGenerator(),
            prompt_constructor=PromptConstructor(ruta_prompt, spec_conclusiones),
        )

    Atributos:
        spec: Contrato estable de identidad y categorías.
        config_validator: Validador que recibe únicamente el bloque de esta
            dimensión.
        variant_generator: Estrategia de generación sintética, o ``None`` cuando no
            está disponible.
        prompt_constructor: Cargador del prompt específico de la dimensión, o
            ``None`` si la dimensión aún no participa en la construcción de prompts.
    """

    spec: DimensionSpec
    config_validator: ConfigValidator
    variant_generator: SinteticGenerator | None = None
    prompt_constructor: PromptConstructor | None = None
