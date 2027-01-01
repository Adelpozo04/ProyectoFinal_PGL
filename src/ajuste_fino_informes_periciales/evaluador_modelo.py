import json
import time
from collections.abc import Iterable
from typing import Any

import torch

from .utils.logger import logger
from .utils.metricas_rendimiento import MetricasRendimiento

class EvaluadorModelo:
    """Ejecuta inferencias y valida las respuestas del modelo para un conjunto de informes."""

    def __init__(
        self,
        modelo,
        tokenizador,
        constructor_prompt,
        dispositivo: str,
        max_tokens_salida: int = 12,
        temperatura: float = 0.0,
    ):
        self.modelo = modelo
        self.tokenizador = tokenizador
        self.constructor_prompt = constructor_prompt
        self.dispositivo = dispositivo
        self.max_tokens_salida = max_tokens_salida
        self.temperatura = temperatura
        self.metricas_inferencia: dict[str, Any] = {}

    def responder(
        self,
        informe_markdown: str,
        prompt_engineering: bool = False,
        dimension_ids: Iterable[str] | None = None,
    ) -> tuple[str, dict | None, str | None]:
        """Consulta al modelo; sin ``dimension_ids`` se piden todas las activas."""

        constructor = (
            self.constructor_prompt
            if dimension_ids is None
            else self.constructor_prompt.para(dimension_ids)
        )
        mensajes = constructor.mensajes(
            informe_markdown,
            prompt_engineering=prompt_engineering,
        )
        mensajes_para_log = [
            self._mensaje_para_log(mensaje, informe_markdown)
            for mensaje in mensajes
        ]
        logger.info(
            'Prompt enviado al modelo sin informe completo',
            log_file='prompts',
            stdout=False,
            mensajes=mensajes_para_log,
            longitud_informe=len(informe_markdown),
        )
        entrada = self.tokenizador.apply_chat_template(
            mensajes,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors='pt',
            return_dict=True,
        ).to(self.dispositivo)
        with torch.inference_mode():
            argumentos_generacion = {
                **entrada,
                'max_new_tokens': self.max_tokens_salida,
                'do_sample': self.temperatura > 0,
                'pad_token_id': self.tokenizador.pad_token_id,
            }
            if self.temperatura > 0:
                argumentos_generacion['temperature'] = self.temperatura
            salida = self.modelo.generate(**argumentos_generacion)
        texto = self.tokenizador.decode(
            salida[0][entrada['input_ids'].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        try:
            return (
                texto,
                constructor.formato_salida.validar_salida(texto),
                None,
            )
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            return texto, None, str(error)

    @staticmethod
    def _mensaje_para_log(
        mensaje: dict[str, Any],
        informe_markdown: str,
    ) -> dict[str, Any]:
        """Oculta el informe del prompt registrado sin modificar el mensaje real."""

        contenido = mensaje['content']
        if informe_markdown:
            contenido = contenido.replace(
                informe_markdown,
                '[INFORME OMITIDO DEL LOG]',
            )
        return {
            **mensaje,
            'content': contenido,
        }

    def evaluar_conjunto(
        self,
        casos: list[dict],
        prompt_engineering: bool = False,
    ) -> list[dict]:
        resultados = []
        tiempos_casos: list[float] = []
        metricas = MetricasRendimiento(self.dispositivo)
        metricas.reiniciar_pico_vram()
        metricas.sincronizar()
        inicio_total = time.perf_counter()

        for caso in casos:
            metricas.sincronizar()
            inicio_caso = time.perf_counter()
            texto, evaluacion, error = self.responder(
                caso['markdown'],
                prompt_engineering=prompt_engineering,
                dimension_ids=caso['salida'],
            )
            metricas.sincronizar()
            duracion_caso = round(time.perf_counter() - inicio_caso, 4)
            tiempos_casos.append(duracion_caso)

            logger.info(
                'Respuesta del modelo',
                caso=caso['path'],
                respuesta=texto,
                tiempo_s=duracion_caso,
            )
            if error is not None:
                logger.warning('Respuesta no válida', caso=caso['path'], error=error)

            resultados.append({
                'id': caso['path'],
                'esperada': dict(caso['salida']),
                'texto': texto,
                'evaluacion': evaluacion,
                'error': error,
                'tiempo_s': duracion_caso,
            })

        metricas.sincronizar()
        duracion_total = round(time.perf_counter() - inicio_total, 4)
        self.metricas_inferencia = {
            'total_s': duracion_total,
            'casos': len(casos),
            'por_caso_s': metricas.resumir_tiempos(
                tiempos_casos,
                incluir_percentiles=True,
            ),
            'vram_pico_mb': metricas.obtener_pico_vram_mb(),
        }
        return resultados
