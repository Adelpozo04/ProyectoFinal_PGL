import json

import torch

from .dimensiones.conclusiones_data import CONCLUSION_DIMENSION_ID
from .utils.logger import logger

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

    def responder(
        self,
        informe_markdown: str,
        prompt_engineering: bool = False,
    ) -> tuple[str, dict | None, str | None]:
        entrada = self.tokenizador.apply_chat_template(
            self.constructor_prompt.mensajes(
                informe_markdown,
                prompt_engineering=prompt_engineering,
            ),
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
                self.constructor_prompt.formato_salida.validar_salida(texto),
                None,
            )
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            return texto, None, str(error)

    def evaluar_conjunto(
        self,
        casos: list[dict],
        prompt_engineering: bool = False,
    ) -> list[dict]:
        resultados = []
        for caso in casos:
            texto, evaluacion, error = self.responder(
                caso['markdown'],
                prompt_engineering=prompt_engineering,
            )

            logger.info('Respuesta del modelo', caso=caso['path'], respuesta=texto)
            if error is not None:
                logger.warning('Respuesta no válida', caso=caso['path'], error=error)

            #TODO esto actualmente solo se aplica a la clave de conclusion, habra que refactorizarlo para cuando se anyadan el 
            # resto de secciones
            resultados.append({
                'id': caso['path'],
                'esperada': caso['salida'][CONCLUSION_DIMENSION_ID],
                'texto': texto,
                'evaluacion': evaluacion,
                'error': error,
            })
        return resultados
