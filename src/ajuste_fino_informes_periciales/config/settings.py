"""Configuración tipada del entrenamiento desde variables y archivo .env."""

import os
from pathlib import Path
from typing import Literal

from dotenv import find_dotenv, load_dotenv
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_PROJECT_ROOT = Path.cwd().resolve()
ENV_FILE = Path(find_dotenv(usecwd=True)) if find_dotenv(usecwd=True) else None
ENV_LOADED = load_dotenv(ENV_FILE, override=False) if ENV_FILE else False

MemoryMode = Literal['auto', 'gpu', 'qlora', 'ram']


class Settings(BaseSettings):
    """Configuración tipada del entrenamiento, cargada desde .env y entorno."""

    project_root: Path = Field(
        default=DEFAULT_PROJECT_ROOT,
        validation_alias='PROJECT_ROOT',
    )
    model_name: str = Field(
        default='Qwen/Qwen2.5-0.5B-Instruct',
        validation_alias='MODEL_NAME',
    )
    memory_mode: MemoryMode = Field(default='auto', validation_alias='MEMORY_MODE')
    output_tokens: int = Field(default=48, ge=1, validation_alias='OUTPUT_TOKENS')
    model_temperature: float = Field(
        default=0.0, ge=0, le=2, validation_alias='MODEL_TEMPERATURE'
    )
    prompt_tokens_desired: int = Field(
        default=10000, ge=1, validation_alias='PROMPT_TOKENS_DESIRED'
    )
    prompt_tokens_min: int = Field(
        default=1024, ge=1, validation_alias='PROMPT_TOKENS_MIN'
    )
    prompt_tokens_ram: int = Field(
        default=10000, ge=1, validation_alias='PROMPT_TOKENS_RAM'
    )
    vram_fraction: float = Field(
        default=0.85, gt=0, le=1, validation_alias='VRAM_FRACTION'
    )
    vram_reserve_bytes: float = Field(
        default=500000000, ge=0, validation_alias='VRAM_RESERVE_BYTES'
    )
    offload_activations: bool = Field(
        default=True, validation_alias='OFFLOAD_ACTIVATIONS'
    )
    epochs: int = Field(default=2, ge=1, validation_alias='LORA_EPOCHS')
    learning_rate: float = Field(
        default=0.0001, gt=0, validation_alias='LORA_LEARNING_RATE'
    )
    lora_rank: int = Field(default=8, ge=1, validation_alias='LORA_RANK')
    lora_alpha: int = Field(default=16, ge=1, validation_alias='LORA_ALPHA')
    lora_dropout: float = Field(
        default=0.0, ge=0, le=1, validation_alias='LORA_DROPOUT'
    )
    dataset_dir: Path = Field(
        default=Path('datos/informes'),
        validation_alias='DATASET_DIR',
    )
    configurations_dir: Path = Field(
        default=Path('configuraciones_variaciones_sinteticas'),
        validation_alias='CONFIGURATIONS_DIR',
    )
    original_reports_dir: Path = Field(
        default=Path('datos/informes/originales'),
        validation_alias='ORIGINAL_REPORTS_DIR',
    )
    prompts_dir: Path = Field(
        default=Path('prompts'),
        validation_alias='PROMPTS_DIR',
    )
    prompts_file: str = Field(
        default='conclusion_evaluation.yaml',
        min_length=1,
        validation_alias='PROMPTS_FILE',
    )
    prompt_key: str = Field(
        default='conclusion_evaluation',
        min_length=1,
        validation_alias='PROMPT_KEY',
    )
    adapter_dir: Path = Field(
        default=Path('output/lora-adapter'),
        validation_alias='ADAPTER_DIR',
    )
    hf_home: Path | None = Field(
        default=None,
        validation_alias='HF_HOME',
    )
    hf_token: str | None = Field(default=None, validation_alias='HF_TOKEN')
    regenerate_synthetic_data: bool = Field(
        default=True, validation_alias='REGENERATE_SYNTHETIC_DATA'
    )
    evaluate_base: bool = Field(default=True, validation_alias='EVALUATE_BASE')
    train_lora: bool = Field(default=True, validation_alias='TRAIN_LORA')
    evaluate_lora: bool = Field(default=True, validation_alias='EVALUATE_LORA')
    show_confusion_matrices: bool = Field(
        default=False, validation_alias='SHOW_CONFUSION_MATRICES'
    )
    log_level: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR'] = Field(
        default='DEBUG', validation_alias='LOG_LEVEL'
    )

    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        case_sensitive=False,
        extra='ignore',
        frozen=True,
        populate_by_name=True,
    )

    @field_validator('hf_home', 'hf_token', mode='before')
    @classmethod
    def normalizar_valores_opcionales(cls, valor):
        if valor is None:
            return None
        if isinstance(valor, str) and valor.strip().lower() in {'', '.', 'none', 'null'}:
            return None
        return valor

    def _resolver_ruta(self, ruta: Path) -> Path:
        ruta = ruta.expanduser()
        return ruta if ruta.is_absolute() else (self.project_root / ruta).resolve()

    @model_validator(mode='after')
    def normalizar_configuracion(self) -> 'Settings':
        project_root = self.project_root.expanduser()
        object.__setattr__(
            self,
            'project_root',
            project_root if project_root.is_absolute() else (DEFAULT_PROJECT_ROOT / project_root).resolve(),
        )
        for campo in (
            'dataset_dir',
            'configurations_dir',
            'original_reports_dir',
            'prompts_dir',
            'adapter_dir',
        ):
            object.__setattr__(self, campo, self._resolver_ruta(getattr(self, campo)))
        if self.hf_home is not None:
            hf_home = self._resolver_ruta(self.hf_home)
            if hf_home == self.project_root:
                object.__setattr__(self, 'hf_home', None)
                os.environ.pop('HF_HOME', None)
            else:
                object.__setattr__(self, 'hf_home', hf_home)
                os.environ['HF_HOME'] = str(hf_home)
                hf_home.mkdir(parents=True, exist_ok=True)
        else:
            os.environ.pop('HF_HOME', None)
        return self


settings = Settings()

from ..utils.logger import logger

logger.setup_logger(settings.log_level)
logger.debug(
    'Detección de configuración',
    execution_dir=settings.project_root,
    env_detected=bool(ENV_FILE),
    env_path=ENV_FILE or 'no encontrado',
    env_loaded=ENV_LOADED,
)
VALORES_SETTINGS = settings.model_dump(mode='json')
VALORES_SETTINGS['hf_token'] = 'configurado' if settings.hf_token else 'no configurado'
for clave, valor in VALORES_SETTINGS.items():
    logger.debug('Parámetro de configuración', parametro=clave, valor=valor)
