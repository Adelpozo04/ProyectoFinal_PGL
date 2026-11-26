import json
import time

import torch
from peft import LoraConfig, get_peft_model

from scripts.cargador_informes import CargadorInformes


class EntrenadorLoRA:
    """Prepara y entrena un adaptador LoRA con ejemplos de informes periciales."""

    def __init__(
        self,
        modelo_base,
        tokenizador,
        constructor_prompt,
        dispositivo: str,
        epocas: int = 2,
        ritmo_aprendizaje: float = 1e-4,
        max_tokens_prompt: int = 768,
    ):
        self.modelo_base = modelo_base
        self.tokenizador = tokenizador
        self.constructor_prompt = constructor_prompt
        self.dispositivo = dispositivo
        self.epocas = epocas
        self.ritmo_aprendizaje = ritmo_aprendizaje
        self.max_tokens_prompt = max_tokens_prompt
        self.modelo = self._crear_modelo()
        self.modelo.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False}
        )
        self.modelo.config.use_cache = False
        self.optimizador = self._crear_optimizador()

    def _crear_optimizador(self):
        return torch.optim.AdamW(
            [parametro for parametro in self.modelo.parameters() if parametro.requires_grad],
            lr=self.ritmo_aprendizaje,
            weight_decay=0.01,
        )

    def _crear_modelo(self):
        configuracion = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=['q_proj', 'v_proj'],
            task_type='CAUSAL_LM',
        )
        return get_peft_model(self.modelo_base, configuracion)

    def _objetivo(self, caso: dict) -> torch.Tensor:
        return self.tokenizador(
            json.dumps(caso['salida'], ensure_ascii=False, separators=(',', ':')),
            return_tensors='pt',
            add_special_tokens=False,
        )['input_ids'][0]

    def _prompt_tokens(self, informe_markdown: str) -> torch.Tensor:
        return self.tokenizador.apply_chat_template(
            self.constructor_prompt.mensajes(informe_markdown),
            add_generation_prompt=True,
            return_tensors='pt',
            return_dict=True,
        )['input_ids'][0]

    def _fragmento_tokens(self, tokens_informe: list[int], presupuesto: int) -> str:
        presupuesto = max(0, presupuesto)
        if len(tokens_informe) <= presupuesto:
            return self.tokenizador.decode(tokens_informe, skip_special_tokens=True).strip()

        tokens_inicio = int(presupuesto * 0.6)
        tokens_final = presupuesto - tokens_inicio
        inicio = tokens_informe[:tokens_inicio]
        final = tokens_informe[-tokens_final:] if tokens_final else []
        return (
            self.tokenizador.decode(inicio, skip_special_tokens=True)
            + '\n\n[... contenido intermedio omitido ...]\n\n'
            + self.tokenizador.decode(final, skip_special_tokens=True)
        ).strip()

    def _compactar_informe(self, informe_markdown: str, caso: dict) -> str:
        tokens_informe = self.tokenizador(
            informe_markdown,
            add_special_tokens=False,
        )['input_ids']
        tokens_objetivo = self._objetivo(caso).numel()
        tokens_estructura = self._prompt_tokens('[INFORME]').numel() + tokens_objetivo + 1
        presupuesto_informe = max(0, self.max_tokens_prompt - tokens_estructura)
        fragmento = self._fragmento_tokens(tokens_informe, presupuesto_informe)

        while (
            self._prompt_tokens(fragmento).numel() + tokens_objetivo + 1
            > self.max_tokens_prompt
        ):
            presupuesto_informe = max(0, int(presupuesto_informe * 0.9) - 8)
            fragmento = self._fragmento_tokens(tokens_informe, presupuesto_informe)
            if presupuesto_informe == 0:
                raise ValueError('El prompt del sistema no deja espacio para el informe.')
        return fragmento

    def ejemplo_entrenamiento(self, caso: dict) -> tuple[torch.Tensor, torch.Tensor]:
        if caso.get('dimension') != self.constructor_prompt.criterio['dimension']:
            raise ValueError(
                f'La dimensión de {caso["informe"]!r} no coincide con la solicitada.'
            )

        informe_compactado = self._compactar_informe(caso['markdown'], caso)
        print(f"informe: {len(informe_compactado)} {informe_compactado[:50]}")
        prompt = self._prompt_tokens(informe_compactado)
        objetivo = self._objetivo(caso)
        tokens = torch.cat([
            prompt,
            objetivo,
            torch.tensor([self.tokenizador.eos_token_id]),
        ])
        if tokens.numel() > self.max_tokens_prompt:
            raise ValueError(
                f'{caso["informe"]}: {tokens.numel()} tokens superan '
                f'el máximo {self.max_tokens_prompt}.'
            )
        etiquetas = tokens.clone()
        etiquetas[:prompt.numel()] = -100
        return tokens, etiquetas

    @staticmethod
    def _es_error_cuda(error: RuntimeError) -> bool:
        mensaje = str(error).casefold()
        indicadores = ('out of memory', 'cudaerror', 'cuda error', 'cudart')
        return any(indicador in mensaje for indicador in indicadores)

    def _pasar_a_cpu(self) -> None:
        print('La operación no cabe en CUDA; continuando en RAM/CPU.')
        self.modelo.to('cpu', dtype=torch.float32)
        self.dispositivo = 'cpu'
        self.optimizador = self._crear_optimizador()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _paso(self, tokens: torch.Tensor, etiquetas: torch.Tensor) -> torch.Tensor:
        tokens = tokens.to(self.dispositivo)
        etiquetas = etiquetas.to(self.dispositivo)
        usar_autocast = self.dispositivo == 'cuda'
        tipo_autocast = next(self.modelo.parameters()).dtype
        with torch.autocast(
            device_type=self.dispositivo,
            dtype=tipo_autocast,
            enabled=usar_autocast,
        ):
            n_objetivo = int((etiquetas != -100).sum())
            logits = self.modelo(
                input_ids=tokens.unsqueeze(0),
                attention_mask=torch.ones_like(tokens).unsqueeze(0),
                logits_to_keep=n_objetivo + 1,
            ).logits[0, :-1]
        perdida = torch.nn.functional.cross_entropy(
            logits.float(), tokens[-n_objetivo:]
        )
        perdida.backward()
        self.optimizador.step()
        self.optimizador.zero_grad(set_to_none=True)
        return perdida.detach().to('cpu')

    @staticmethod
    def _formatear_duracion(segundos: float) -> str:
        horas, resto = divmod(int(segundos), 3600)
        minutos, segundos = divmod(resto, 60)
        return f'{horas:02d}:{minutos:02d}:{segundos:02d}'

    def entrenar(self, casos: list[dict]):
        if not casos:
            raise ValueError('No hay casos para entrenar LoRA.')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.modelo.train()
        self.optimizador.zero_grad(set_to_none=True)
        nombre_modelo = self.modelo_base.config._name_or_path
        print(f'Modelo en entrenamiento: {nombre_modelo}')
        total_casos = self.epocas * len(casos)
        casos_completados = 0
        inicio_entrenamiento = time.perf_counter()
        for epoca in range(1, self.epocas + 1):
            perdida_total = 0.0
            for numero, caso in enumerate(casos, 1):
                inicio_caso = time.perf_counter()
                print(
                    f'Procesando informe {numero}/{len(casos)} '
                    f'(época {epoca}/{self.epocas})...'
                )
                tokens, etiquetas = self.ejemplo_entrenamiento(caso)
                try:
                    perdida = self._paso(tokens, etiquetas)
                except RuntimeError as error:
                    if self.dispositivo != 'cuda' or not self._es_error_cuda(error):
                        raise
                    self.optimizador.zero_grad(set_to_none=True)
                    self._pasar_a_cpu()
                    perdida = self._paso(tokens, etiquetas)
                perdida_total += perdida.item()
                del tokens, etiquetas, perdida
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                casos_completados += 1
                duracion_caso = time.perf_counter() - inicio_caso
                tiempo_transcurrido = time.perf_counter() - inicio_entrenamiento
                tiempo_restante = (
                    tiempo_transcurrido / casos_completados
                    * (total_casos - casos_completados)
                )
                print(
                    f'  Informe {numero}/{len(casos)} terminado en '
                    f'{self._formatear_duracion(duracion_caso)}. '
                    f'Progreso {casos_completados}/{total_casos}; '
                    f'tiempo restante estimado: '
                    f'{self._formatear_duracion(tiempo_restante)} '
                    f'(entrenamiento en {self.dispositivo})'
                )
            print(f'Época {epoca}: pérdida {perdida_total / len(casos):.4f}')
        self.modelo.eval()
        return self.modelo
