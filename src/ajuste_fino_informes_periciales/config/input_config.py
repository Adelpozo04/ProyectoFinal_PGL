"""Configuración opcional de entrenamiento recibida por línea de comandos."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from .combinations_config import CombinationsConfig
from ..utils.logger import logger

_CARACTERES_INVALIDOS_WINDOWS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_NOMBRES_RESERVADOS_WINDOWS = frozenset({
    'CON',
    'PRN',
    'AUX',
    'NUL',
    *(f'COM{i}' for i in range(1, 10)),
    *(f'LPT{i}' for i in range(1, 10)),
})


def _validar_nombre_windows(valor: str, campo: str) -> str:
    if not valor or not valor.strip():
        raise ValueError(f'{campo} no puede estar vacío ni contener solo espacios.')
    if valor != valor.strip() or valor.endswith('.'):
        raise ValueError(
            f'{campo} no puede empezar ni terminar con espacios ni terminar en punto.'
        )
    if valor in {'.', '..'}:
        raise ValueError(f'{campo} no puede ser "." ni "..".')
    if _CARACTERES_INVALIDOS_WINDOWS.search(valor):
        raise ValueError(
            f'{campo} contiene caracteres no válidos para nombres de archivo en Windows.'
        )
    base_sin_extension = valor.split('.', 1)[0].upper()
    if base_sin_extension in _NOMBRES_RESERVADOS_WINDOWS:
        raise ValueError(
            f'{campo} utiliza un nombre reservado de Windows ({base_sin_extension}).'
        )
    return valor


class ModelConfig(BaseModel):
    """Configuración del modelo base, presupuesto de tokens y generación."""

    model_name: str = Field(min_length=1)
    prompt_tokens_desired: int = Field(default=10000, ge=1)
    prompt_tokens_min: int = Field(default=1024, ge=1)
    output_tokens: int = Field(ge=1)
    model_temperature: float = Field(ge=0, le=2)
    model_seed: int = Field(default=1, ge=0, le=2**32 - 1)
    fail_on_token_limit: bool = False


class TrainingConfig(BaseModel):
    """Hiperparámetros del entrenamiento LoRA."""

    epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    lora_rank: int = Field(ge=1)
    lora_alpha: int = Field(ge=1)
    lora_dropout: float = Field(ge=0, le=1)
    offload_activations: bool


class ExecutionsConfig(BaseModel):
    """Fases de ejecución y límites de evaluación."""

    evaluate_base: bool
    train_lora: bool
    evaluate_lora: bool
    max_validation_data: int | None = None

    @field_validator('max_validation_data')
    @classmethod
    def validar_max_validation_data(cls, valor: int | None) -> int | None:
        if valor is None or valor == -1:
            return valor
        if valor < 1:
            raise ValueError(
                'max_validation_data debe ser mayor que cero, -1 o null.'
            )
        return valor

    @property
    def limite_validacion(self) -> int | None:
        """Devuelve el límite efectivo de validación o None si se ignora."""
        if self.max_validation_data is None or self.max_validation_data == -1:
            return None
        return self.max_validation_data


class GenerationConfig(BaseModel):
    """Opciones de regeneración, reparto y combinaciones del dataset sintético."""

    regenerate_synthetic_data: bool
    train_ratio: float = Field(default=0.7, ge=0, le=1)
    validation_ratio: float = Field(default=0.15, ge=0, le=1)
    test_ratio: float = Field(default=0.15, ge=0, le=1)
    combinations: CombinationsConfig = Field(default_factory=CombinationsConfig)

    @model_validator(mode='after')
    def validar_ratios(self) -> 'GenerationConfig':
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError('Las proporciones train/validation/test deben sumar 1.')
        return self


class OutputConfig(BaseModel):
    """Opciones de presentación y generación de informes."""

    show_confusion_matrices: bool = False
    generate_html_report: bool = False


class InputConfig(BaseModel):
    """Configuración completa de entrenamiento y evaluación LoRA."""

    # ge = greater or equal
    # gt = greater than
    # le = less or equal

    experiment_name: str = Field(default='default', min_length=1)
    description: str = ''
    dimensions: list[str] | None = None
    executions: ExecutionsConfig
    model: ModelConfig
    training: TrainingConfig
    generation: GenerationConfig
    output: OutputConfig

    @field_validator('experiment_name')
    @classmethod
    def validar_experiment_name(cls, valor: str) -> str:
        return _validar_nombre_windows(valor, 'experiment_name')

    @property
    def config_hash(self) -> str:
        """Hash determinista corto (SHA-256) de la configuración relevante del experimento.

        Excluye ``description``, ``output``, ``executions`` y
        ``generation.regenerate_synthetic_data`` para que cambios de documentación,
        presentación o flags de ejecución (como ``--solo-inferencia-lora``) no
        alteren el identificador ni rompan la localización del adaptador.
        """
        datos_relevantes = self.model_dump(
            mode='json',
            exclude={
                'description': True,
                'output': True,
                'executions': True,
                'generation': {'regenerate_synthetic_data'},
            },
        )
        canonico = json.dumps(
            datos_relevantes,
            sort_keys=True,
            ensure_ascii=False,
            separators=(',', ':'),
        )
        return hashlib.sha256(canonico.encode('utf-8')).hexdigest()[:8]

    @property
    def identificador_salida(self) -> str:
        """Identificador único para archivos de salida (<experiment_name>-<hash>)."""
        return f'{self.experiment_name}-{self.config_hash}'

    @field_validator('dimensions')
    @classmethod
    def validar_dimensions(cls, valor: list[str] | None) -> list[str] | None:
        if valor is None:
            return None
        if not valor:
            raise ValueError(
                'dimensions no puede ser una lista vacía; usa null para todas.'
            )
        if any(not isinstance(d, str) or not d.strip() for d in valor):
            raise ValueError(
                'Cada elemento de dimensions debe ser un identificador no vacío.'
            )
        if len(set(valor)) != len(valor):
            raise ValueError('dimensions no puede contener valores repetidos.')
        return valor


def cargar_input_config(
    json_value: str | None = None,
    json_path: Path | None = None,
) -> InputConfig:
    """Carga y valida una configuración completa del entrenamiento."""
    if json_value is not None and json_path is not None:
        raise ValueError('Indica --config-file o --config-json, no ambos.')

    if json_path is not None:
        ruta = json_path.expanduser().resolve()
        if ruta.is_dir():
            ruta = ruta / 'config.json'
        if not ruta.is_file():
            raise FileNotFoundError(f'No existe el archivo de configuración: {ruta}')
        try:
            datos: Any = json.loads(ruta.read_text(encoding='utf-8'))
        except json.JSONDecodeError as error:
            raise ValueError(f'El archivo de configuración no es JSON válido: {ruta}') from error
    elif json_value is not None:
        try:
            datos = json.loads(json_value)
        except json.JSONDecodeError as error:
            raise ValueError('--config-json no contiene JSON válido.') from error
    else:
        datos = {}

    if not isinstance(datos, dict):
        raise ValueError('La configuración debe ser un objeto JSON.')
    return InputConfig.model_validate(datos)


def cargar_input_config_con_fallback(
    json_value: str | None,
    json_path: Path | None,
    ruta_predeterminada: Path,
) -> InputConfig:
    """Valida la entrada indicada y usa la configuración por defecto si faltan campos."""
    if json_value is None and json_path is None:
        return cargar_input_config(json_path=ruta_predeterminada)

    try:
        return cargar_input_config(json_value=json_value, json_path=json_path)
    except ValidationError as error:
        faltan_campos = any(detalle['type'] == 'missing' for detalle in error.errors())
        if not faltan_campos:
            raise
        campos_faltantes = [
            '.'.join(str(parte) for parte in detalle['loc'])
            for detalle in error.errors()
            if detalle['type'] == 'missing'
        ]
        logger.warning(
            'Configuración incompleta; se usará la configuración predeterminada como fallback',
            origen=str(json_path) if json_path is not None else '--config-json',
            campos_faltantes=campos_faltantes,
            ruta_predeterminada=str(ruta_predeterminada),
        )

    try:
        return cargar_input_config(json_path=ruta_predeterminada)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(
            'La configuración indicada está incompleta y la configuración '
            f'predeterminada no es válida: {ruta_predeterminada}. {error}'
        ) from error

