"""Punto de entrada para preparar datos, entrenar LoRA/QLoRA y evaluar el adaptador."""

import argparse
import time
from pathlib import Path

from .config.combinations_config import CombinationsConfig
from .config.input_config import (
    GenerationConfig,
    InputConfig,
    cargar_input_config_con_fallback,
)
from .config.settings import settings
from .core import DimensionHandler
from .datos import CargadorInformes, GeneradorManager
from .dimension_factory import DimensionFactory
from .evaluacion import ComparadorResultados, InformeHtml
from .utils.prompt_manager import PromptManager
from .entrenador_lora import EntrenadorLoRA
from .evaluador_modelo import EvaluadorModelo
from .gestor_modelo import GestorModelo
from .utils.limite_tokens_error import LimiteTokensError
from .utils.prompt_tokens_stats import PromptTokensStats
from .utils.reproducibilidad import activar_determinismo, fijar_semilla
from .utils.logger import logger


def preparar_datos(
    regenerar: bool,
    dimensiones: list[DimensionHandler] | None = None,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    combinaciones: CombinationsConfig | None = None,
) -> tuple[list[dict], list[dict]]:
    """
    Carga entrenamiento y validación sin acceder al conjunto de test.

    Si regenerar es True, regenera los informes sintéticos.
    """
    if dimensiones is None:
        dimensiones = DimensionFactory().CreateDimensions()
    if regenerar:
        manager = GeneradorManager(dimensiones, combinaciones)
        manager.generar_variaciones_sinteticas(
            ruta_configuraciones=settings.configurations_dir,
            ruta_originales=settings.original_reports_dir,
            ruta_dataset=settings.dataset_dir,
            train=train_ratio,
            validation=validation_ratio,
            test=test_ratio,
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
    metricas_salida: dict | None = None,
) -> list[dict]:
    evaluador = EvaluadorModelo(
        modelo=modelo,
        tokenizador=tokenizador,
        constructor_prompt=constructor,
        dispositivo=dispositivo,
        max_tokens_salida=configuracion.model.output_tokens,
        temperatura=configuracion.model.model_temperature,
    )
    fijar_semilla(configuracion.model.model_seed)
    resultados = evaluador.evaluar_conjunto(
        casos,
        prompt_engineering=prompt_engineering,
    )
    if metricas_salida is not None:
        metricas_salida.update(evaluador.metricas_inferencia)
    return resultados

def entrenar(
    configuracion: InputConfig,
    max_archivos_validacion: int | None = None,
) -> None:

    activar_determinismo()
    factory = DimensionFactory()
    dimensiones = factory.CreateDimensions(configuracion.dimensions)
    no_seleccionadas = {
        handler.spec.id for handler in factory.CreateDimensions()
    } - {handler.spec.id for handler in dimensiones}
    combinaciones = configuracion.generation.combinations.sin_dimensiones(
        no_seleccionadas
    )
    inicio_datos = time.perf_counter()
    entrenamiento, validacion = preparar_datos(
        configuracion.generation.regenerate_synthetic_data,
        dimensiones,
        configuracion.generation.train_ratio,
        configuracion.generation.validation_ratio,
        configuracion.generation.test_ratio,
        combinaciones=combinaciones,
    )
    tiempo_preparacion_datos_s = round(time.perf_counter() - inicio_datos, 4)
    limite_validacion = (
        max_archivos_validacion
        if max_archivos_validacion is not None
        else configuracion.executions.limite_validacion
    )
    if (
        limite_validacion is not None
        and limite_validacion < len(validacion)
    ):
        validacion = validacion[:limite_validacion]
        logger.info(
            'Evaluación limitada',
            max_archivos_validacion=limite_validacion,
        )

    constructor = PromptManager(dimensiones)

    gestor_modelo = GestorModelo(
        settings,
        configuracion.model,
        offload_activations=configuracion.training.offload_activations,
    )
    inicio_carga_modelo = time.perf_counter()
    cargado = gestor_modelo.cargar()
    tiempo_carga_modelo_s = round(time.perf_counter() - inicio_carga_modelo, 4)

    modelo_base = cargado.modelo
    tokenizador = cargado.tokenizador

    logger.info(
        'Configuración del modelo',
        modelo=configuracion.model.model_name,
        modo_memoria=cargado.modo_memoria,
        temperatura=configuracion.model.model_temperature,
        output_tokens=configuracion.model.output_tokens,
        prompt_tokens=cargado.max_tokens_prompt,
        dispositivo=cargado.dispositivo,
    )

    estadisticas = PromptTokensStats(
        tokenizador,
        constructor,
        configuracion.model.model_name,
    )
    conteos = estadisticas.contar(entrenamiento)

    # mostrar las stats de los informes y sus prompts
    estadisticas.mostrar(conteos)

    if configuracion.model.fail_on_token_limit:
        usados = conteos if configuracion.executions.train_lora else []
        if (
            configuracion.executions.evaluate_base
            or configuracion.executions.evaluate_lora
        ):
            usados = usados + estadisticas.contar(validacion)
        excedidos = [
            conteo
            for conteo in usados
            if conteo['total_tokens'] > cargado.max_tokens_prompt
        ]
        if excedidos:
            raise LimiteTokensError(excedidos, cargado.max_tokens_prompt)

    comparaciones = []
    metricas_por_abreviatura: dict[str, dict] = {}
    tiempos_generales = {
        'tiempo_preparacion_datos_s': tiempo_preparacion_datos_s,
        'tiempo_carga_modelo_s': tiempo_carga_modelo_s,
    }
    
    if configuracion.executions.evaluate_base:

        logger.info('Evaluando modelo base')
        metricas_inferencia_base: dict = {}
        resultados_base = evaluar(
            modelo_base,
            tokenizador,
            constructor,
            cargado.dispositivo,
            validacion,
            prompt_engineering=True,
            configuracion=configuracion,
            metricas_salida=metricas_inferencia_base,
        )
        comparaciones.append({
            'nombre_completo': 'Modelo base con prompt engineering',
            'abreviatura': 'BASE',
            'resultados': resultados_base,
        })
        metricas_por_abreviatura['BASE'] = {
            **tiempos_generales,
            'inferencia': metricas_inferencia_base,
        }

    ruta_adaptador = settings.adapter_dir / configuracion.identificador_salida

    if not configuracion.executions.train_lora:
        if configuracion.executions.evaluate_lora:
            logger.info('Cargando adaptador LoRA guardado para inferencia')
            inicio_carga_adaptador = time.perf_counter()
            modelo_lora = gestor_modelo.cargar_adaptador(
                modelo_base,
                ruta_adaptador=ruta_adaptador,
            )
            tiempo_carga_adaptador_s = round(
                time.perf_counter() - inicio_carga_adaptador, 4
            )
            metricas_inferencia_lora: dict = {}
            resultados_lora = evaluar(
                modelo_lora,
                tokenizador,
                constructor,
                cargado.dispositivo,
                validacion,
                prompt_engineering=False,
                configuracion=configuracion,
                metricas_salida=metricas_inferencia_lora,
            )
            comparaciones.append({
                'nombre_completo': 'Modelo con adaptador LoRA',
                'abreviatura': 'LORA',
                'resultados': resultados_lora,
            })
            metricas_por_abreviatura['LORA'] = {
                **tiempos_generales,
                'tiempo_carga_adaptador_s': tiempo_carga_adaptador_s,
                'inferencia': metricas_inferencia_lora,
            }
        _finalizar_evaluacion(
            configuracion,
            comparaciones,
            dimensiones,
            metricas_por_abreviatura=metricas_por_abreviatura,
        )
        return

    # Los pesos iniciales de LoRA y el dropout dependen de la semilla.
    fijar_semilla(configuracion.model.model_seed)
    entrenador = EntrenadorLoRA(
        modelo_base=modelo_base,
        tokenizador=tokenizador,
        constructor_prompt=constructor,
        dispositivo=cargado.dispositivo,
        epocas=configuracion.training.epochs,
        ritmo_aprendizaje=configuracion.training.learning_rate,
        max_tokens_prompt=cargado.max_tokens_prompt,
        lora_rank=configuracion.training.lora_rank,
        lora_alpha=configuracion.training.lora_alpha,
        lora_dropout=configuracion.training.lora_dropout,
        offload_activaciones=configuracion.training.offload_activations,
        recortar_informes=not configuracion.model.fail_on_token_limit,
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
    metricas_entrenamiento = getattr(entrenador, 'metricas_entrenamiento', None)

    ruta_adaptador.mkdir(parents=True, exist_ok=True)
    modelo_lora.save_pretrained(ruta_adaptador)
    tokenizador.save_pretrained(ruta_adaptador)
    logger.info('Adaptador guardado', ruta=ruta_adaptador)

    if configuracion.executions.evaluate_lora:

        logger.info('Evaluando modelo con adaptador LoRA')
        metricas_inferencia_lora = {}
        resultados_lora = evaluar(
            modelo_lora,
            tokenizador,
            constructor,
            entrenador.dispositivo,
            validacion,
            prompt_engineering=False,
            configuracion=configuracion,
            metricas_salida=metricas_inferencia_lora,
        )
        comparaciones.append({
            'nombre_completo': 'Modelo con adaptador LoRA',
            'abreviatura': 'LORA',
            'resultados': resultados_lora,
        })
        metricas_lora = {
            **tiempos_generales,
            'inferencia': metricas_inferencia_lora,
        }
        if isinstance(metricas_entrenamiento, dict):
            metricas_lora['entrenamiento'] = metricas_entrenamiento
        metricas_por_abreviatura['LORA'] = metricas_lora

    _finalizar_evaluacion(
        configuracion,
        comparaciones,
        dimensiones,
        metricas_por_abreviatura=metricas_por_abreviatura,
    )


def _finalizar_evaluacion(
    configuracion: InputConfig,
    comparaciones: list[dict],
    dimensiones: list[DimensionHandler],
    metricas_por_abreviatura: dict[str, dict] | None = None,
) -> None:
    if not comparaciones:
        if configuracion.output.generate_html_report:
            logger.warning(
                'No se ha generado el informe HTML porque no hay resultados de inferencia.'
            )
        return

    especificaciones = [dimension.spec for dimension in dimensiones]
    ComparadorResultados(comparaciones, especificaciones).mostrar(
        mostrar_matrices=configuracion.output.show_confusion_matrices
    )

    sufijo = configuracion.identificador_salida
    metadatos_base = {
        'experiment_name': configuracion.experiment_name,
        'experiment_id': sufijo,
        'config_hash': configuracion.config_hash,
        'description': configuracion.description,
        'model_name': configuracion.model.model_name,
        'config': configuracion.model_dump(mode='json'),
    }
    for comparacion in comparaciones:
        abreviatura = comparacion['abreviatura']
        tipo_resultado = abreviatura.lower()
        metadatos = dict(metadatos_base)
        if (
            metricas_por_abreviatura
            and abreviatura in metricas_por_abreviatura
        ):
            metadatos['metricas_rendimiento'] = metricas_por_abreviatura[
                abreviatura
            ]
        ruta_json = InformeHtml(
            [comparacion],
            especificaciones,
        ).guardar_resultados(
            settings.results_output_dir
            / f'resultados-{tipo_resultado}-{sufijo}.json',
            metadatos=metadatos,
        )
        logger.info('Resultados de inferencia guardados', ruta=ruta_json)

    if configuracion.output.generate_html_report:
        es_comparativo = len(comparaciones) > 1
        ruta_plantilla = (
            settings.report_template_file
            if es_comparativo
            else settings.inference_report_template_file
        )
        prefijo_informe = (
            'informe-comparacion'
            if es_comparativo
            else 'informe-inferencia'
        )
        ruta_html = InformeHtml(
            comparaciones,
            especificaciones,
            ruta_plantilla=ruta_plantilla,
            comparativo=es_comparativo,
        ).generar_solo_html(
            settings.report_output_dir / f'{prefijo_informe}-{sufijo}.html',
        )
        logger.info('Informe HTML generado', ruta=ruta_html)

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

    grupo_inferencia = parser.add_mutually_exclusive_group()
    grupo_inferencia.add_argument(
        '--solo-inferencia',
        action='store_true',
        help='Evalúa el modelo base sin entrenar ni evaluar un adaptador LoRA.',
    )
    grupo_inferencia.add_argument(
        '--solo-inferencia-lora',
        action='store_true',
        help=(
            'Evalúa el adaptador guardado en ADAPTER_DIR sobre el modelo '
            'configurado, sin entrenar.'
        ),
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

    parser.add_argument(
        '--train-ratio',
        type=float,
        help='Proporción de entrenamiento al regenerar datos sintéticos.',
    )
    parser.add_argument(
        '--validation-ratio',
        type=float,
        help='Proporción de validación al regenerar datos sintéticos.',
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        help='Proporción de test al regenerar datos sintéticos; usa 0 para omitirlo.',
    )
    parser.add_argument(
        '--generate-html-report',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Genera o no el informe HTML a partir de los resultados de inferencia.',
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

    cambios_ratios = {
        nombre: getattr(argumentos, nombre)
        for nombre in ('train_ratio', 'validation_ratio', 'test_ratio')
        if getattr(argumentos, nombre) is not None
    }
    if cambios_ratios:
        try:
            generacion = GenerationConfig.model_validate({
                **configuracion.generation.model_dump(),
                **cambios_ratios,
            })
            configuracion = configuracion.model_copy(update={
                'generation': generacion,
            })
        except ValueError as error:
            parser.error(str(error))

    if argumentos.generate_html_report is not None:
        configuracion = configuracion.model_copy(update={
            'output': configuracion.output.model_copy(update={
                'generate_html_report': argumentos.generate_html_report,
            }),
        })

    if argumentos.solo_inferencia:
        configuracion = configuracion.model_copy(update={
            'executions': configuracion.executions.model_copy(update={
                'evaluate_base': True,
                'train_lora': False,
                'evaluate_lora': False,
            }),
            'generation': configuracion.generation.model_copy(update={
                'regenerate_synthetic_data': False,
            }),
        })
    elif argumentos.solo_inferencia_lora:
        configuracion = configuracion.model_copy(update={
            'executions': configuracion.executions.model_copy(update={
                'evaluate_base': False,
                'train_lora': False,
                'evaluate_lora': True,
            }),
            'generation': configuracion.generation.model_copy(update={
                'regenerate_synthetic_data': False,
            }),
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
