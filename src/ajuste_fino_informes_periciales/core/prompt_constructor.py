"""Carga y acceso a la configuración de prompts de una dimensión.

Una dimensión no necesita una implementación propia mientras su prompt pueda
describirse mediante YAML. En ese caso se instancia directamente esta clase con
la ruta del archivo específico. Si una dimensión futura necesita lógica dinámica
o una transformación especial, podrá especializar este contrato sin cambiar el
``PromptManager``.
"""

from pathlib import Path
from typing import Any

import yaml

from .dimension_spec import DimensionSpec


class PromptConstructor:
    """Proporciona el contenido declarativo de un prompt de dimensión.

    ``PromptConstructor`` no construye el mensaje completo ni valida respuestas
    del modelo. Su única responsabilidad es localizar el YAML, cargarlo y
    exponer la información que el manager necesita para combinar dimensiones:

    - ``contenido`` devuelve el objeto YAML de la dimensión;
    - ``clave_evaluacion`` obtiene el id que debe aparecer en la respuesta;
    - ``DimensionSpec.valores_permitidos`` proporciona las categorías válidas.

    Args:
        ruta_prompt: archivo YAML con la configuración de la dimensión. Debe
            declarar únicamente la información descriptiva del criterio; la
            identidad y las categorías se toman del ``DimensionSpec``.
        dimension_spec: contrato de identidad y categorías de la dimensión.
    """

    def __init__(self, ruta_prompt: Path, dimension_spec: DimensionSpec):
        self.ruta_prompt = ruta_prompt
        self.dimension_spec = dimension_spec

    def contenido(self) -> dict[str, Any]:
        """Carga el YAML y añade la identidad del ``DimensionSpec``.

        Los campos ``clave_evaluacion`` y ``valores_permitidos`` se escriben
        siempre a partir del contrato de código, incluso si el YAML contiene
        valores antiguos o inconsistentes.
        """
        if not self.ruta_prompt.is_file():
            raise FileNotFoundError(f'No existe el archivo de prompt: {self.ruta_prompt}')
        contenido_yaml = yaml.safe_load(
            self.ruta_prompt.read_text(encoding='utf-8-sig')
        )
        if not isinstance(contenido_yaml, dict):
            raise ValueError(f'{self.ruta_prompt}: el prompt debe ser un objeto YAML.')
        contenido = dict(contenido_yaml)
        contenido['clave_evaluacion'] = self.dimension_spec.id
        contenido['valores_permitidos'] = list(
            self.dimension_spec.valores_permitidos
        )
        return contenido

    def clave_evaluacion(self) -> str:
        """Devuelve directamente el id usado como clave JSON de evaluación."""
        return self.dimension_spec.id
