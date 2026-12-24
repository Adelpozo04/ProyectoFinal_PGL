"""Punto de entrada para preparar datos, entrenar LoRA/QLoRA y evaluar el adaptador."""

import argparse
from pathlib import Path

from .config.input_config import InputConfig, cargar_input_config_con_fallback
from .config.settings import settings
from .core import DimensionHandler
from .datos import CargadorInformes, GeneradorManager
from .dimension_factory import DimensionFactory
from .evaluacion import ComparadorResultados
from .utils.prompt_manager import PromptManager
from .entrenador_lora import EntrenadorLoRA
from .evaluador_modelo import EvaluadorModelo
from .gestor_modelo import GestorModelo
from .utils.prompt_tokens_stats import PromptTokensStats
from .utils.logger import logger


def preparar_datos(
    regenerar: bool,
    dimensiones: list[DimensionHandler] | None = None,
) -> tuple[list[dict], list[dict]]:
    """
    Carga entrenamiento y validación sin acceder al conjunto de test.

    Si regenerar es True, regenera los informes sintéticos.
    """
    if dimensiones is None:
        dimensiones = DimensionFactory().CreateDimensions()
    if regenerar:
        manager = GeneradorManager(dimensiones)
        manager.generar_variaciones_sinteticas(
            ruta_configuraciones=settings.configurations_dir,
            ruta_originales=settings.original_reports_dir,
            ruta_dataset=settings.dataset_dir,
            train=0.7,
            validation=0.15,
            test=0.15,
            ignorar_dimensiones_sin_handler=True,
        )

    cargador = CargadorInformes(
        settings.dataset_dir,
        (dimension.spec for dimension in dimensiones),
    )
    entrenamiento, validacion = cargador.cargar_entrenamiento_validacion()

    logger.info(
        'Dataset de entrenamiento cargado',
        total=len(entrenamiento),
        resumen=cargador.resumen(entrenamiento),
    )

    logger.info(
        'Dataset de validación cargado',
        total=len(validacion),
        resumen=cargador.resumen(validacion),
    )

    return entrenamiento, validacion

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

def entrenar(
    configuracion: InputConfig,
    max_archivos_validacion: int | None = None,
) -> None:

    dimensiones = DimensionFactory().CreateDimensions()
    entrenamiento, validacion = preparar_datos(
        configuracion.regenerate_synthetic_data,
        dimensiones,
    )
    if (
        max_archivos_validacion is not None
        and max_archivos_validacion < len(validacion)
    ):
        validacion = validacion[:max_archivos_validacion]
        logger.info(
            'Evaluación limitada',
            max_archivos_validacion=max_archivos_validacion,
        )

    constructor = PromptManager(dimensiones)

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

    # mostrar las stats de los informes y sus prompts
    PromptTokensStats(tokenizador, constructor, settings.model_name).mostrar(conteos)

    comparaciones = []
    
    if configuracion.evaluate_base:

        logger.info('Evaluando modelo base')
        resultados_base = evaluar(
            modelo_base,
            tokenizador,
            constructor,
            cargado.dispositivo,
            validacion,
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
            ComparadorResultados(
                comparaciones,
                (dimension.spec for dimension in dimensiones),
            ).mostrar(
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

        logger.info('Evaluando modelo con adaptador LoRA')
        resultados_lora = evaluar(
            modelo_lora,
            tokenizador,
            constructor,
            entrenador.dispositivo,
            validacion,
            prompt_engineering=False,
            configuracion=configuracion,
        )
        comparaciones.append({
            'nombre_completo': 'Modelo con adaptador LoRA',
            'abreviatura': 'LORA',
            'resultados': resultados_lora,
        })

    if comparaciones:
        ComparadorResultados(
            comparaciones,
            (dimension.spec for dimension in dimensiones),
        ).mostrar(
            mostrar_matrices=configuracion.show_confusion_matrices
        )

# TODO: pasar a una clase a parte en utils?
def _entero_positivo(valor: str) -> int:
    try:
        numero = int(valor)
    except ValueError as error:
        raise argparse.ArgumentTypeError('Debe indicarse un número entero.') from error
    if numero < 1:
        raise argparse.ArgumentTypeError('El número debe ser mayor que cero.')
    return numero


def create_parser() -> argparse.ArgumentParser:
    """
    Crea un parser para los distintos argumentos que se puedan utilizar en la llamada al programa
    No recibe argumentos
    Devuelve el parser configurado y listo para usar

    Si en el futuro se agregan mas argumentos, extender esta funcion
    """


    parser = argparse.ArgumentParser(
        description='Prepara datos, entrena LoRA/QLoRA y compara resultados.'
    )

    # argumento tipo JSON completo, por si queremos pasarle un JSON directamente por consola (no un fichero)
    # el JSON contiene la informacion de configuracion
    parser.add_argument(
        '--config-json',
        metavar='JSON',
        help='Configuración JSON proporcionada directamente.',
    )

    # ruta a un fichero JSON con la informacion de configuracion
    parser.add_argument(
        '--config-file',
        type=Path,
        metavar='RUTA',
        help='Archivo JSON o directorio que contiene config.json.',
    )

    parser.add_argument(
        '--solo-inferencia',
        action='store_true',
        help='Evalúa el modelo base sin entrenar ni evaluar un adaptador LoRA.',
    )

    parser.add_argument(
        '--max-archivos-validacion',
        type=_entero_positivo,
        metavar='N',
        help=(
            'Limita a los N primeros casos de validación usados en la evaluación; '
            'no limita el entrenamiento.'
        ),
    )

    return parser


def main() -> None:

    # creamos el parser y parseamos los argumentos recibidos para la ejecucion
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

    if argumentos.solo_inferencia:
        configuracion = configuracion.model_copy(update={
            'evaluate_base': True,
            'train_lora': False,
            'evaluate_lora': False,
        })

    logger.info(
        'Configuración recibida por el entrenador',
        **configuracion.model_dump(),
    )
    entrenar(
        configuracion,
        max_archivos_validacion=argumentos.max_archivos_validacion,
    )


if __name__ == '__main__':
    
    main()
