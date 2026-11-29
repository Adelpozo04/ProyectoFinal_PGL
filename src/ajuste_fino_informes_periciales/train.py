"""Punto de entrada para preparar datos, entrenar LoRA/QLoRA y evaluar el adaptador."""

from .config.settings import settings
from .datos import CargadorInformes
from .evaluacion import ComparadorResultados
from .utils.constructor_prompt import ConstructorPrompt
from .entrenador_lora import EntrenadorLoRA
from .evaluador_modelo import EvaluadorModelo
from .gestor_modelo import GestorModelo
from .utils.prompt_tokens_stats import PromptTokensStats
from .utils.logger import logger


def preparar_datos() -> tuple[list[dict], list[dict]]:
    cargador = CargadorInformes(settings.dataset_dir)
    entrenamiento, test = cargador.cargar_todo(
        regenerar=settings.regenerate_synthetic_data
    )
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
) -> list[dict]:
    evaluador = EvaluadorModelo(
        modelo=modelo,
        tokenizador=tokenizador,
        constructor_prompt=constructor,
        dispositivo=dispositivo,
        max_tokens_salida=settings.output_tokens,
        temperatura=settings.model_temperature,
    )
    return evaluador.evaluar_conjunto(
        casos,
        prompt_engineering=prompt_engineering,
    )


def entrenar() -> None:
    entrenamiento, test = preparar_datos()
    constructor = ConstructorPrompt()

    cargado = GestorModelo(settings).cargar()
    modelo_base = cargado.modelo
    tokenizador = cargado.tokenizador
    logger.info(
        'Configuración del modelo',
        modelo=settings.model_name,
        modo_memoria=cargado.modo_memoria,
        temperatura=settings.model_temperature,
        output_tokens=settings.output_tokens,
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
    if settings.evaluate_base:
        resultados_base = evaluar(
            modelo_base,
            tokenizador,
            constructor,
            cargado.dispositivo,
            test,
            prompt_engineering=True,
        )
        comparaciones.append({
            'nombre_completo': 'Modelo base con prompt engineering',
            'abreviatura': 'BASE',
            'resultados': resultados_base,
        })

    if not settings.train_lora:
        if comparaciones:
            ComparadorResultados(comparaciones).mostrar(
                mostrar_matrices=settings.show_confusion_matrices
            )
        return

    entrenador = EntrenadorLoRA(
        modelo_base=modelo_base,
        tokenizador=tokenizador,
        constructor_prompt=constructor,
        dispositivo=cargado.dispositivo,
        epocas=settings.epochs,
        ritmo_aprendizaje=settings.learning_rate,
        max_tokens_prompt=cargado.max_tokens_prompt,
        lora_rank=settings.lora_rank,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        offload_activaciones=settings.offload_activations,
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

    if settings.evaluate_lora:
        resultados_lora = evaluar(
            modelo_lora,
            tokenizador,
            constructor,
            entrenador.dispositivo,
            test,
            prompt_engineering=False,
        )
        comparaciones.append({
            'nombre_completo': 'Modelo con adaptador LoRA',
            'abreviatura': 'LORA',
            'resultados': resultados_lora,
        })

    if comparaciones:
        ComparadorResultados(comparaciones).mostrar(
            mostrar_matrices=settings.show_confusion_matrices
        )


def main() -> None:
    entrenar()


if __name__ == '__main__':
    main()
