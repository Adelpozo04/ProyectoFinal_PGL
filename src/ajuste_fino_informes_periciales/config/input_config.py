"""Configuración opcional de entrenamiento recibida por línea de comandos."""

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, model_validator

from .combinations_config import CombinationsConfig


class InputConfig(BaseModel):
    """Configuración completa de entrenamiento y evaluación LoRA."""

    # ge = greater or equal
    # gt = greater than
    # le = less or equal

    epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    output_tokens: int = Field(ge=1)
    model_temperature: float = Field(ge=0, le=2)
    lora_rank: int = Field(ge=1)
    lora_alpha: int = Field(ge=1)
    lora_dropout: float = Field(ge=0, le=1)
    offload_activations: bool
    evaluate_base: bool
    train_lora: bool
    evaluate_lora: bool
    regenerate_synthetic_data: bool
    show_confusion_matrices: bool
    generate_html_report: bool = False
    fail_on_token_limit: bool = False
    train_ratio: float = Field(default=0.7, ge=0, le=1)
    validation_ratio: float = Field(default=0.15, ge=0, le=1)
    test_ratio: float = Field(default=0.15, ge=0, le=1)
    combinations: CombinationsConfig = Field(default_factory=CombinationsConfig)

    @model_validator(mode='after')
    def validar_ratios(self) -> 'InputConfig':
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError('Las proporciones train/validation/test deben sumar 1.')
        return self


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

    try:
        return cargar_input_config(json_path=ruta_predeterminada)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(
            'La configuración indicada está incompleta y la configuración '
            f'predeterminada no es válida: {ruta_predeterminada}. {error}'
        ) from error

