"""Composición y validación de prompts para las dimensiones activas.

El manager es la fachada que usan entrenamiento y evaluación. Recibe handlers
ya construidos, carga el prompt común y combina con él la configuración
descriptiva de cada dimensión.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..config.settings import settings
from ..core import DimensionHandler
from .formato_salida import FormatoSalida


class PromptTemplate(BaseModel):
    """Estructura mínima y cerrada del archivo YAML base.

    ``system_message`` contiene las instrucciones generales del agente y
    ``user_message_template`` contiene la petición junto con el informe.
    Ambos campos se completan con las variables preparadas por
    :meth:`PromptManager._variables`.
    """

    system_message: str = Field(min_length=1)
    user_message_template: str = Field(min_length=1)
    model_config = ConfigDict(extra='forbid', frozen=True)


class PromptManager:
    """Coordina la construcción de prompts para una o varias dimensiones.

    Esta clase separa tres responsabilidades:

    * **Configuración:** obtiene del código la identidad y las categorías de cada
      dimensión mediante ``DimensionSpec``.
    * **Composición:** combina el contenido descriptivo de los YAML de dimensión
      con las instrucciones comunes de ``prompt_comun.yaml``.
    El manager no conoce reglas concretas sobre conclusiones, fechas u otras
    dimensiones. Solo espera que cada ``DimensionHandler`` proporcione un
    ``PromptConstructor`` capaz de cargar su YAML. Esto permite activar nuevas
    dimensiones sin añadir condicionales en esta clase.

    Flujo general:

    1. recibe los handlers de las dimensiones activas;
    2. rechaza una lista vacía o dimensiones repetidas;
    3. verifica que todas las dimensiones tienen configuración de prompt;
    4. carga el prompt común;
    5. carga los YAML específicos y combina sus datos con sus ``DimensionSpec``;
    6. prepara los criterios, las claves y las restricciones JSON;
    7. construye los mensajes para el modelo cuando se solicita una evaluación;
    8. entrega el formato a la clase responsable de validarlo.

    El manager admite una sola dimensión, como ocurre actualmente con
    ``conclusion``, y también varias. En el segundo caso, la salida debe contener
    una clave por dimensión:

    .. code-block:: json

        {
          "conclusion": "correcto",
          "fechas": "incorrecto"
        }
    """

    def __init__(
        self,
        dimensiones: list[DimensionHandler],
        ruta_prompt_comun: Path | None = None,
    ):
        """Inicializa el manager y prepara la configuración de las dimensiones.

        Args:
            dimensiones: handlers que participarán en la evaluación. El orden de
                esta lista se conserva al agrupar criterios y construir la salida.
            ruta_prompt_comun: ruta opcional al YAML común. Si no se proporciona,
                se utiliza ``prompts/prompt_comun.yaml`` desde la configuración
                global del proyecto.

        Raises:
            ValueError: si no hay dimensiones, hay ids repetidos, falta un
                constructor de prompt o el YAML de una dimensión no contiene
                directrices válidas.
            FileNotFoundError: si no existe el YAML base o alguno de los YAML
                específicos.

        Durante la inicialización se guardan varios datos derivados:

        ``dimensiones``
            Handlers originales, necesarios para acceder a los ``DimensionSpec``.
        ``plantilla_comun``
            Mensajes comunes validados mediante ``PromptTemplate``.
        ``_datos_dimensiones``
            Contenido de cada YAML, enriquecido por ``PromptConstructor`` con la
            clave y las categorías procedentes del código.
        ``directrices_dimensiones``
            Objetivo y criterios de cada dimensión, agrupados por id cuando hay
            varias. Las instrucciones se incluyen aparte, etiquetadas por
            dimensión, para que sean más fáciles de seguir.
        ``formato_salida``
            Objeto ``FormatoSalida`` que construye y valida el contrato JSON.
        """
        if not dimensiones:
            raise ValueError('Debe indicarse al menos una dimensión.')
        if len({dimension.spec.id for dimension in dimensiones}) != len(dimensiones):
            raise ValueError('No se pueden usar dimensiones repetidas.')
        constructores = []
        for dimension in dimensiones:
            if dimension.prompt_constructor is None:
                raise ValueError(
                    'Todas las dimensiones deben tener constructor de prompt.'
                )
            constructores.append(dimension.prompt_constructor)
        self.dimensiones = dimensiones
        self.ruta_prompt_comun = (
            ruta_prompt_comun
            or settings.prompts_dir / settings.common_prompt_file
        )
        self.plantilla_comun = self._cargar_prompt_comun()
        self._datos_dimensiones = [
            constructor.contenido() for constructor in constructores
        ]
        for dimension, datos in zip(dimensiones, self._datos_dimensiones):
            if not isinstance(datos.get('objetivo'), str) or not datos['objetivo'].strip():
                raise ValueError(
                    f'El prompt de {dimension.spec.id!r} debe contener un objetivo.'
                )
            if (
                not isinstance(datos.get('criterios'), list)
                or not datos['criterios']
                or not all(isinstance(criterio, str) and criterio.strip()
                           for criterio in datos['criterios'])
            ):
                raise ValueError(
                    f'El prompt de {dimension.spec.id!r} debe contener criterios.'
                )
            if (
                not isinstance(datos.get('instrucciones'), list)
                or not all(
                    isinstance(instruccion, str) and instruccion.strip()
                    for instruccion in datos['instrucciones']
                )
            ):
                raise ValueError(
                    f'El prompt de {dimension.spec.id!r} debe contener instrucciones.'
                )
        self.directrices_dimensiones = self._directrices_dimensiones()
        self.formato_salida = FormatoSalida(dimensiones)
        self._parciales: dict[tuple[str, ...], 'PromptManager'] = {}

    def para(self, dimension_ids: Iterable[str]) -> 'PromptManager':
        """Devuelve un manager limitado a las dimensiones que cubre un informe.

        El prompt y el contrato JSON resultantes solo mencionan esas dimensiones.

        Raises:
            ValueError: si no se indica ninguna o alguna no está activa.
        """
        solicitadas = set(dimension_ids)
        activas = [
            dimension
            for dimension in self.dimensiones
            if dimension.spec.id in solicitadas
        ]
        ids = tuple(dimension.spec.id for dimension in activas)
        if not solicitadas or solicitadas != set(ids):
            raise ValueError(
                f'Dimensiones no válidas para el prompt: {sorted(solicitadas)}.'
            )
        if len(activas) == len(self.dimensiones):
            return self
        if ids not in self._parciales:
            self._parciales[ids] = PromptManager(activas, self.ruta_prompt_comun)
        return self._parciales[ids]

    def _cargar_prompt_comun(self) -> PromptTemplate:
        """Carga y valida el archivo YAML de instrucciones comunes.

        El YAML base debe ser un objeto con exactamente dos campos:

        ``system_message``
            Instrucciones generales del agente y restricciones comunes.
        ``user_message_template``
            Texto de la petición que incluye el informe y el formato esperado.

        La validación se realiza con ``PromptTemplate`` para detectar campos
        ausentes, cadenas vacías o propiedades no admitidas antes de procesar
        cualquier informe.
        """
        if not self.ruta_prompt_comun.is_file():
            raise FileNotFoundError(
                f'No existe el archivo de prompt común: {self.ruta_prompt_comun}'
            )
        contenido = yaml.safe_load(
            self.ruta_prompt_comun.read_text(encoding='utf-8-sig')
        )
        if not isinstance(contenido, dict):
            raise ValueError(
                f'{self.ruta_prompt_comun}: el prompt común debe ser un objeto YAML.'
            )
        return PromptTemplate.model_validate(contenido)

    def _directrices_dimensiones(self) -> dict[str, Any]:
        """Agrupa las directrices de todas las dimensiones activas.

        Con una sola dimensión devuelve directamente sus campos ``objetivo`` y
        ``criterios``. Con varias dimensiones crea un objeto cuyas claves son
        los ids canónicos de ``DimensionSpec``.

        La identidad de cada dimensión se obtiene del handler y no del YAML.
        """
        directrices = [
            {
                'objetivo': datos['objetivo'],
                'criterios': datos['criterios'],
            }
            for datos in self._datos_dimensiones
        ]
        return directrices[0] if len(directrices) == 1 else {
            dimension.spec.id: directriz
            for dimension, directriz in zip(self.dimensiones, directrices)
        }

    def _variables(self, informe_markdown: str) -> dict[str, str]:
        """Prepara todos los valores que se insertan en los mensajes.

        ``directrices_dimensiones`` se convierte a texto etiquetado. Se evita
        deliberadamente serializarlo como JSON con las mismas claves que la
        respuesta final, porque los modelos pequeños tienden a copiar ese objeto
        como si fuera el formato de salida.

        ``formato_salida_dimensiones`` se entrega como texto plano generado por
        :meth:`FormatoSalida.obtener_instrucciones_salida`. Contiene la
        estructura final, las decisiones permitidas y restricciones explícitas.
        Deliberadamente no se envía el contrato de ``obtener_formato_salida``:
        sus metadatos describen el contrato, pero no representan la respuesta que
        debe producir el modelo.

        ``dimensiones_activas`` contiene los ids canónicos usados por las claves
        de salida.

        Args:
            informe_markdown: texto completo del informe que se enviará al modelo.

        Raises:
            ValueError: si el informe no es una cadena con contenido.
        """
        if not isinstance(informe_markdown, str) or not informe_markdown.strip():
            raise ValueError('El informe pericial debe contener texto no vacío.')
        instrucciones = [
            f'Dimensión {dimension.spec.id}: {instruccion}'
            for dimension, datos in zip(self.dimensiones, self._datos_dimensiones)
            for instruccion in datos.get('instrucciones', [])
        ]
        return {
            'directrices_dimensiones': self._formatear_directrices_dimensiones(),
            'formato_salida_dimensiones': (
                self.formato_salida.obtener_instrucciones_salida()
            ),
            'informe_pericial': informe_markdown,
            'dimensiones_activas': ', '.join(
                dimension.spec.id for dimension in self.dimensiones
            ),
            'instrucciones_dimensiones': '\n'.join(
                f'  - {instruccion}' for instruccion in instrucciones
            ),
        }
    
    def _formatear_directrices_dimensiones(self) -> str:
        """Convierte las directrices en texto sin imitar el JSON de salida."""

        if len(self.dimensiones) == 1:
            datos = [
                (self.dimensiones[0].spec.id, self.directrices_dimensiones)
            ]
        else:
            datos = [
                (dimension.spec.id, self.directrices_dimensiones[dimension.spec.id])
                for dimension in self.dimensiones
            ]

        bloques = []
        for dimension_id, directriz in datos:
            criterios = '\n'.join(
                f'- {criterio}' for criterio in directriz['criterios']
            )
            bloques.append(
                f'Dimensión {dimension_id}\n'
                f'Objetivo: {directriz["objetivo"]}\n'
                f'Criterios:\n{criterios}'
            )
        return '\n\n'.join(bloques)
    
    def mensajes(self, informe_markdown: str, prompt_engineering: bool = False) -> list[dict]:
        """Construye los dos mensajes que recibe el modelo conversacional.

        El método completa las plantillas del YAML base con las variables de
        ``_variables`` y devuelve la estructura esperada por
        ``tokenizer.apply_chat_template``:

        .. code-block:: python

            [
                {"role": "system", "content": "..."},
                {"role": "user", "content": "..."},
            ]

        ``prompt_engineering`` permite mantener una firma uniforme para los
        consumidores del manager. Las instrucciones se controlan mediante los
        archivos YAML y el parámetro no altera el contenido.

        Raises:
            ValueError: si el informe está vacío o una plantilla contiene un
                placeholder que el manager no conoce.
        """
        variables = self._variables(informe_markdown)
        try:
            return [
                {
                    'role': 'system',
                    'content': self.plantilla_comun.system_message.format(**variables),
                },
                {
                    'role': 'user',
                    'content': self.plantilla_comun.user_message_template.format(**variables),
                },
            ]
        except KeyError as error:
            raise ValueError(f'Placeholder no admitido en la plantilla: {error.args[0]}') from error

