"""Punto de entrada para preparar datos, entrenar LoRA/QLoRA y evaluar el adaptador."""

import argparse
from pathlib import Path

from .config.input_config import InputConfig, cargar_input_config_con_fallback
from .config.settings import settings
from .datos import CargadorInformes
from .evaluacion import ComparadorResultados
from .utils.constructor_prompt import ConstructorPrompt
from .entrenador_lora import EntrenadorLoRA
from .evaluador_modelo import EvaluadorModelo
from .gestor_modelo import GestorModelo
from .utils.prompt_tokens_stats import PromptTokensStats
from .utils.logger import logger


def preparar_datos(regenerar: bool) -> tuple[list[dict], list[dict]]:
    cargador = CargadorInformes(settings.dataset_dir)
    entrenamiento, test = cargador.cargar_todo(regenerar=regenerar)
    logger.info(
        'Dataset de entrenamiento cargado',
        total=len(entrenamiento),
        resumen=cargador.resumen(entrenamiento),
    )
    logger.info(
        'Dataset de test cargado',
        total=len(test),
        resumen=cargador.resumen(test),
    )
    return entrenamiento, test


def evaluar(
    modelo,
    tokenizador,
    constructor,
    dispositivo: str,
    casos: list[dict],
    prompt_engineering: bool,
    configuracion: InputConfig,
) -> list[dict]:
    evaluador = EvaluadorModelo(
        modelo=modelo,
        tokenizador=tokenizador,
        constructor_prompt=constructor,
        dispositivo=dispositivo,
        max_tokens_salida=configuracion.output_tokens,
        temperatura=configuracion.model_temperature,
    )
    return evaluador.evaluar_conjunto(
        casos,
        prompt_engineering=prompt_engineering,
    )


def entrenar(configuracion: InputConfig) -> None:
    entrenamiento, test = preparar_datos(configuracion.regenerate_synthetic_data)
    constructor = ConstructorPrompt()

    cargado = GestorModelo(
        settings,
        offload_activations=configuracion.offload_activations,
    ).cargar()
    modelo_base = cargado.modelo
    tokenizador = cargado.tokenizador
    logger.info(
        'Configuración del modelo',
        modelo=settings.model_name,
        modo_memoria=cargado.modo_memoria,
        temperatura=configuracion.model_temperature,
        output_tokens=configuracion.output_tokens,
        prompt_tokens=cargado.max_tokens_prompt,
        dispositivo=cargado.dispositivo,
    )

    conteos = PromptTokensStats(
        tokenizador,
        constructor,
        settings.model_name,
    ).contar(entrenamiento)
    PromptTokensStats(tokenizador, constructor, settings.model_name).mostrar(conteos)

    comparaciones = []
    if configuracion.evaluate_base:
        resultados_base = evaluar(
            modelo_base,
            tokenizador,
            constructor,
            cargado.dispositivo,
            test,
            prompt_engineering=True,
            configuracion=configuracion,
        )
        comparaciones.append({
            'nombre_completo': 'Modelo base con prompt engineering',
            'abreviatura': 'BASE',
            'resultados': resultados_base,
        })

    if not configuracion.train_lora:
        if comparaciones:
            ComparadorResultados(comparaciones).mostrar(
                mostrar_matrices=configuracion.show_confusion_matrices
            )
        return

    entrenador = EntrenadorLoRA(
        modelo_base=modelo_base,
        tokenizador=tokenizador,
        constructor_prompt=constructor,
        dispositivo=cargado.dispositivo,
        epocas=configuracion.epochs,
        ritmo_aprendizaje=configuracion.learning_rate,
        max_tokens_prompt=cargado.max_tokens_prompt,
        lora_rank=configuracion.lora_rank,
        lora_alpha=configuracion.lora_alpha,
        lora_dropout=configuracion.lora_dropout,
        offload_activaciones=configuracion.offload_activations,
    )
    logger.info(
        'Adaptador LoRA preparado',
        parametros_entrenables=sum(
            parametro.numel()
            for parametro in entrenador.modelo.parameters()
            if parametro.requires_grad
        ),
    )
    modelo_lora = entrenador.entrenar(entrenamiento)

    settings.adapter_dir.mkdir(parents=True, exist_ok=True)
    modelo_lora.save_pretrained(settings.adapter_dir)
    tokenizador.save_pretrained(settings.adapter_dir)
    logger.info('Adaptador guardado', ruta=settings.adapter_dir)

    if configuracion.evaluate_lora:
        resultados_lora = evaluar(
            modelo_lora,
            tokenizador,
            constructor,
            entrenador.dispositivo,
            test,
            prompt_engineering=False,
            configuracion=configuracion,
        )
        comparaciones.append({
            'nombre_completo': 'Modelo con adaptador LoRA',
            'abreviatura': 'LORA',
            'resultados': resultados_lora,
        })

    if comparaciones:
        ComparadorResultados(comparaciones).mostrar(
            mostrar_matrices=configuracion.show_confusion_matrices
        )

def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Prepara datos, entrena LoRA/QLoRA y compara resultados.'
    )
    parser.add_argument(
        '--config-json',
        metavar='JSON',
        help='Configuración JSON proporcionada directamente.',
    )
    parser.add_argument(
        '--config-file',
        type=Path,
        metavar='RUTA',
        help='Archivo JSON o directorio que contiene config.json.',
    )
    return parser


def main() -> None:
    parser = create_parser()
    argumentos = parser.parse_args()
    try:
        configuracion = cargar_input_config_con_fallback(
            json_value=argumentos.config_json,
            json_path=argumentos.config_file,
            ruta_predeterminada=settings.default_config_file,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    logger.info(
        'Configuración recibida por el entrenador',
        **configuracion.model_dump(),
    )
    entrenar(configuracion)


if __name__ == '__main__':
    
    main()
