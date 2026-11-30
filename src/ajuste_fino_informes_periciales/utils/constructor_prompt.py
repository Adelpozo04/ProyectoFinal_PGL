import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..datos import CargadorInformes
from ..config.settings import settings
from .logger import logger


class PromptTemplate(BaseModel):
    """Mensajes de una entrada del catálogo YAML de prompts."""

    system_message: str = Field(min_length=1)
    user_message_template: str = Field(min_length=1)

    model_config = ConfigDict(extra='forbid', frozen=True)


class ConstructorPrompt:
    """Construye prompts a partir de plantillas YAML y valida la salida JSON.

    TODO: al incorporar nuevas dimensiones, parametrizar la clave, los criterios
    y el formato de salida para cada una de ellas.
    """

    #TODO cambiar esto para que sea capaz de recoger todas las secciones a examinar
    # Clave y valores permitidos del contrato de evaluación actual.
    clave_evaluacion = CargadorInformes.CLAVE_EVALUACION
    valores_permitidos = CargadorInformes.VALORES_PERMITIDOS

    #Directivas que tiene el modelo a la hora de predecir un resultado en especifico
    criterio = {
        'dimension': 'coherencia_conclusiones',
        'elemento_evaluado': 'conclusiones',
        'objetivo': (
            'Comparar exclusivamente las conclusiones con el resto del informe pericial '
            'y determinar si son coherentes entre sí.'
        ),
        'criterios': [
            'Detectar contradicciones entre una conclusión y los antecedentes, hallazgos, análisis, limitaciones o propuestas del informe.',
            'Detectar conclusiones que afirmen como demostrada una relación que el propio informe presenta como hipótesis, posibilidad o dato pendiente.',
            'Detectar una conclusión incompatible con medidas, hechos, fechas o localizaciones descritos en el resto del informe.',
            'Usar "no se puede determinar" cuando una conclusión se refiere a información, documentos, ensayos, autorizaciones, mediciones o hechos que no aparecen expresamente en el informe.',
        ],
    }

    #Safeguard que debe respetar el modelo para el formato de la salida
    formato_salida = {
        'tipo': 'JSON',
        'claves_permitidas': [clave_evaluacion],
        'valores_permitidos': sorted(valores_permitidos),
        'ejemplo': {clave_evaluacion: 'correcto'},
        'restricciones': 'Devolver únicamente el JSON, sin explicaciones, evidencias ni otros campos.',
    }

    def __init__(
        self,
        ruta_prompts: Path | None = None,
        clave_prompt: str | None = None,
    ):
        """Inicializa la fuente YAML y valida la entrada seleccionada."""
        # Settings aporta la ruta por defecto, pero puede sustituirse en usos o pruebas concretas.
        self.ruta_prompts = ruta_prompts or settings.prompts_dir / settings.prompts_file
        self.clave_prompt = clave_prompt or settings.prompt_key
        self.plantilla = self._cargar_plantilla()
        logger.debug(
            'Plantilla de prompt cargada',
            ruta=self.ruta_prompts,
            clave=self.clave_prompt,
        )

    def _cargar_plantilla(self) -> PromptTemplate:
        """Carga el catálogo YAML y valida los mensajes de la clave seleccionada."""
        if not self.ruta_prompts.is_file():
            raise FileNotFoundError(f'No existe el archivo de prompts: {self.ruta_prompts}')
        contenido = yaml.safe_load(self.ruta_prompts.read_text(encoding='utf-8-sig'))
        if not isinstance(contenido, dict) or self.clave_prompt not in contenido:
            raise ValueError(
                f'{self.ruta_prompts}: falta la clave de prompt {self.clave_prompt!r}.'
            )
        return PromptTemplate.model_validate(contenido[self.clave_prompt])

    def construir_solicitud(self, informe_markdown: str) -> dict:
        """Metodo encargado de configurar la solucitud haciendo uso de los distintos prompts declarados por los desarrolladores
                                
        Parámetros:
            informe_markdown: string que almacena todo el texto en formato md del informe que se va a evaluar

        Devuelve:
            Diccionario con las directrices y safeguards que debe cumplir el modelo junto al informe que usa de dato de entrada
        """

        if not isinstance(informe_markdown, str) or not informe_markdown.strip():
            raise ValueError('El informe pericial debe contener texto no vacío.')
        return {
            'criterio': self.criterio,
            'formato_salida': self.formato_salida,
            'informe_pericial': informe_markdown,
        }

    def _variables_plantilla(self, informe_markdown: str) -> dict[str, str]:
        """Serializa los datos que reemplazan los placeholders de la plantilla YAML."""
        solicitud = self.construir_solicitud(informe_markdown)
        return {
            'criterio': json.dumps(solicitud['criterio'], ensure_ascii=False, indent=2),
            'formato_salida': json.dumps(
                solicitud['formato_salida'], ensure_ascii=False, indent=2
            ),
            'formato_json': '{"evaluacion_conclusiones":"correcto"}',
            'informe_pericial': solicitud['informe_pericial'],
        }

    def mensajes(self, informe_markdown: str, prompt_engineering: bool = False) -> list[dict]:
        """Metodo encargado de establecer los mensajes que tiene el sistema de base y el mensaje/peticion que recibe del usuario
                                        
        Parámetros:
            informe_markdown: string que almacena todo el texto en formato md del informe que se va a evaluar
            prompt_engineering: bool que indica si queremos hacer uso del texto de configuracion del sistema

        Devuelve:
            Lista con dos diccionarios, el del sistema con sus directrices y el de la peticion del usuario con su informacion y peticiones
        """
        #Texto base que tiene el sistema
        logger.debug(
            'Renderizando prompt YAML',
            prompt_engineering=prompt_engineering,
            clave=self.clave_prompt,
        )
        # Se preparan los valores que sustituyen los placeholders definidos en el YAML.
        variables = self._variables_plantilla(informe_markdown)
        try:
            sistema = self.plantilla.system_message.format(**variables)
            usuario = self.plantilla.user_message_template.format(**variables)
        except KeyError as error:
            raise ValueError(f'Placeholder no admitido en la plantilla: {error.args[0]}') from error
        
        #Se devuelve el mensaje del sistema y del usuario formateadas
        return [
            {'role': 'system', 'content': sistema},
            {'role': 'user', 'content': usuario},
        ]

    def parsear(self, texto: str) -> dict:
        """Valida que la salida del modelo sea JSON con la clave y valor permitidos."""
        limpio = texto.strip()
        if limpio.startswith('```'):
            lineas = limpio.splitlines()
            if len(lineas) < 3 or lineas[-1].strip() != '```':
                raise ValueError('El bloque de código JSON no está cerrado.')
            limpio = '\n'.join(lineas[1:-1]).strip()
        resultado = json.loads(limpio)
        if not isinstance(resultado, dict) or set(resultado) != {self.clave_evaluacion}:
            raise ValueError(f'La salida solo puede contener la clave "{self.clave_evaluacion}".')
        if resultado[self.clave_evaluacion] not in self.valores_permitidos:
            raise ValueError(f'Valor no permitido: {resultado[self.clave_evaluacion]!r}')
        return resultado
