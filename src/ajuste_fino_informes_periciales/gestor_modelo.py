from dataclasses import dataclass
import importlib.util
from pathlib import Path

from .config.input_config import ModelConfig
from .config.settings import MemoryMode, Settings
from .utils.logger import logger

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from transformers.integrations import sdpa_attention

@dataclass(frozen=True)
class ModeloCargado:
    modelo: object
    tokenizador: object
    modo_memoria: MemoryMode
    dispositivo: str
    dtype: torch.dtype
    max_tokens_prompt: int


class GestorModelo:
    def __init__(
        self,
        configuracion: Settings,
        model_config: ModelConfig,
        offload_activations: bool,
    ):
        self.configuracion = configuracion
        self.model_config = model_config
        self.offload_activations = offload_activations

    def _argumentos_huggingface(self) -> dict:
        argumentos = {'token': self.configuracion.hf_token}
        if self.configuracion.hf_home is not None:
            argumentos['cache_dir'] = str(self.configuracion.hf_home)
        return argumentos

    def _mostrar_diagnostico_cache(self) -> None:
        from huggingface_hub.constants import HF_HOME

        cache_dir = Path(self.configuracion.hf_home or HF_HOME).expanduser().resolve()
        repositorio = self.model_config.model_name.replace('/', '--')
        snapshots = cache_dir / 'hub' / f'models--{repositorio}' / 'snapshots'
        logger.debug(
            'Parámetros de resolución del modelo',
            repositorio=self.model_config.model_name,
            cache_huggingface=cache_dir,
            token_hf_configurado=bool(self.configuracion.hf_token),
        )
        disponibles = []
        if snapshots.is_dir():
            disponibles = sorted(ruta.name for ruta in snapshots.iterdir() if ruta.is_dir())
        logger.debug('Snapshots locales', snapshots=disponibles or ['ninguno'])

    def _verificar_modelo_disponible(self) -> None:
        self._mostrar_diagnostico_cache()
        try:
            snapshot_download(
                repo_id=self.model_config.model_name,
                allow_patterns=['config.json'],
                **self._argumentos_huggingface(),
            )
        except HfHubHTTPError as error:
            raise RuntimeError(
                'No se puede resolver el modelo en Hugging Face. '
                f'Status={error.response.status_code if error.response else "sin respuesta"}; '
                f'repositorio={self.model_config.model_name!r}. '
                'Comprueba el nombre del modelo, la conectividad y HF_TOKEN.'
            ) from error
        except OSError as error:
            raise RuntimeError(
                'No se encontró config.json localmente ni se pudo descargar. '
                f'Repositorio={self.model_config.model_name!r}; '
                'comprueba la red, el DNS/proxy y la caché Hugging Face mostrada arriba.'
            ) from error

    def _configurar_memoria_gpu(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(
                self.configuracion.vram_fraction,
                device=torch.cuda.current_device(),
            )
            torch.backends.cuda.matmul.allow_tf32 = True

            # El kernel SDPA de PyTorch CUDA/Windows no soporta GQA
            # en este entorno y termina cayendo a la atención matemática.
            sdpa_attention.use_gqa_in_sdpa = (
                lambda attention_mask, key, value: False
            )

    def estimar_memoria(self, modo: str) -> tuple[float, float]:
        config = AutoConfig.from_pretrained(
            self.model_config.model_name,
            **self._argumentos_huggingface(),
        )
        with torch.device('meta'):
            esqueleto = AutoModelForCausalLM.from_config(config)
        parametros = sum(parametro.numel() for parametro in esqueleto.parameters())
        del esqueleto

        oculta = config.hidden_size
        intermedia = config.intermediate_size
        embeddings = config.vocab_size * oculta * (
            1 if config.tie_word_embeddings else 2
        )
        pesos = (
            (parametros - embeddings) * 0.56 + embeddings * 2
            if modo == 'qlora'
            else parametros * 2
        )
        capas = config.num_hidden_layers
        puntos_control = (
            0
            if self.offload_activations and modo != 'ram'
            else capas * oculta
        )
        activaciones_por_token = 2.5 * 2 * (
            puntos_control + oculta * 20 + intermedia * 4
        )
        return pesos, activaciones_por_token

    def tokens_que_caben(self, modo: str) -> int:
        if modo == 'ram':
            return self.configuracion.prompt_tokens_ram
        if modo == 'qlora' and importlib.util.find_spec('bitsandbytes') is None:
            return 0
        if not torch.cuda.is_available():
            return 0

        libre, total = torch.cuda.mem_get_info()
        disponible = (
            min(libre, total * self.configuracion.vram_fraction)
            - self.configuracion.vram_reserve_bytes
        )
        pesos, activaciones_por_token = self.estimar_memoria(modo)
        return max(0, int((disponible - pesos) / activaciones_por_token))

    def seleccionar_modo(self) -> MemoryMode:
        solicitado = self.configuracion.memory_mode
        if not torch.cuda.is_available():
            logger.warning('CUDA no disponible; se usa RAM/CPU')
            return 'ram'
        if solicitado != 'auto':
            return solicitado

        for candidato in ('gpu', 'qlora', 'ram'):
            caben = self.tokens_que_caben(candidato)
            logger.debug(
                'Estimación de capacidad de memoria',
                modo=candidato,
                tokens_aproximados=caben,
            )
            if caben >= self.model_config.prompt_tokens_min:
                return candidato
        return 'ram'

    def cargar(self) -> ModeloCargado:
        self._verificar_modelo_disponible()
        self._configurar_memoria_gpu()
        modo = self.seleccionar_modo()
        max_tokens = min(
            self.model_config.prompt_tokens_desired,
            self.tokens_que_caben(modo),
        )
        if max_tokens < self.model_config.prompt_tokens_min:
            raise MemoryError(
                f'Con MEMORY_MODE={modo!r} solo caben {max_tokens} tokens. '
                'Prueba qlora o ram.'
            )

        dispositivo = 'cpu' if modo == 'ram' else 'cuda'
        if dispositivo == 'cpu':
            dtype = torch.bfloat16
        else:
            dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )

        tokenizador = AutoTokenizer.from_pretrained(
            self.model_config.model_name,
            **self._argumentos_huggingface(),
        )
        if tokenizador.pad_token_id is None:
            tokenizador.pad_token = tokenizador.eos_token

        argumentos_carga = {
            'torch_dtype': dtype,
            'device_map': {'': 0 if dispositivo == 'cuda' else 'cpu'},
            'use_kernels': False, # para no usar triton?
            'attn_implementation': 'sdpa',
            **self._argumentos_huggingface(),
        }
        if modo == 'qlora':
            argumentos_carga['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )

        modelo = AutoModelForCausalLM.from_pretrained(
            self.model_config.model_name,
            **argumentos_carga,
        ).eval()
        if dispositivo == 'cuda':
            propiedades = torch.cuda.get_device_properties(0)
            logger.info(
                'Modelo cargado',
                dispositivo=torch.cuda.get_device_name(0),
                memoria_gb=f'{propiedades.total_memory / 1e9:.1f}',
                modo=modo,
                precision=dtype,
                max_tokens=max_tokens,
            )
        else:
            logger.info(
                'Modelo cargado',
                dispositivo='RAM/CPU',
                modo=modo,
                precision=dtype,
                max_tokens=max_tokens,
            )

        return ModeloCargado(
            modelo=modelo,
            tokenizador=tokenizador,
            modo_memoria=modo,
            dispositivo=dispositivo,
            dtype=dtype,
            max_tokens_prompt=max_tokens,
        )

    def cargar_adaptador(self, modelo, ruta_adaptador: Path | None = None):
        """Carga sobre el modelo base el adaptador LoRA indicado o ADAPTER_DIR."""

        ruta_adaptador = (
            ruta_adaptador.expanduser().resolve()
            if ruta_adaptador is not None
            else self.configuracion.adapter_dir
        )
        configuracion_adaptador = ruta_adaptador / 'adapter_config.json'
        if not configuracion_adaptador.is_file():
            raise FileNotFoundError(
                'No se encontró un adaptador LoRA en '
                f'{ruta_adaptador}. Entrena primero o corrige ADAPTER_DIR.'
            )

        modelo_lora = PeftModel.from_pretrained(
            modelo,
            str(ruta_adaptador),
            is_trainable=False,
        ).eval()
        logger.info(
            'Adaptador LoRA cargado',
            ruta=ruta_adaptador,
            modelo_base=self.model_config.model_name,
        )
        return modelo_lora
