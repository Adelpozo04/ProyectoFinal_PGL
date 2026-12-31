import argparse
from pathlib import Path

from .config.input_config import cargar_input_config_con_fallback
from .config.settings import settings
from .datos.generador_manager import GeneradorManager
from .dimension_factory import DimensionFactory
from .utils.logger import logger


def _numero_split(valor: str) -> int | float:
    try:
        return int(valor)
    except ValueError:
        try:
            return float(valor)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f'No es una cantidad o proporción válida: {valor!r}.'
            ) from error


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Genera variantes sintéticas multidimensionales.'
    )
    parser.add_argument(
        '--dimension',
        dest='dimensions',
        action='append',
        help='Dimensión a registrar. Si se omite, se registran todas.',
    )
    parser.add_argument('--train', type=_numero_split, default=0.7)
    parser.add_argument('--validation', type=_numero_split, default=0.15)
    parser.add_argument('--test', type=_numero_split, default=0.15)
    parser.add_argument(
        '--ignorar-dimensiones-sin-handler',
        action='store_true',
        help='Ignora dimensiones configuradas sin handler o generador disponible.',
    )
    parser.add_argument(
        '--config-file',
        type=Path,
        metavar='RUTA',
        help=(
            'JSON de configuración del que se lee el bloque generation.combinations. '
            'Si se omite, se usa la configuración predeterminada.'
        ),
    )
    parser.add_argument(
        '--solo-comprobar',
        action='store_true',
        help=(
            'Muestra las dimensiones y mezclas de cada informe y comprueba sus '
            'conflictos sin escribir archivos.'
        ),
    )
    return parser


def main() -> None:
    parser = create_parser()
    argumentos = parser.parse_args()
    try:
        configuracion = cargar_input_config_con_fallback(
            json_value=None,
            json_path=argumentos.config_file,
            ruta_predeterminada=settings.default_config_file,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    factory = DimensionFactory()
    dimensiones_objetivo = (
        argumentos.dimensions
        if argumentos.dimensions is not None
        else configuracion.dimensions
    )
    handlers = factory.CreateDimensions(dimensiones_objetivo)
    no_seleccionadas = {
        handler.spec.id for handler in factory.CreateDimensions()
    } - {handler.spec.id for handler in handlers}
    manager = GeneradorManager(
        handlers,
        configuracion.generation.combinations.sin_dimensiones(no_seleccionadas),
    )
    if argumentos.solo_comprobar:
        manager.comprobar_configuraciones(
            settings.configurations_dir,
            settings.original_reports_dir,
            argumentos.ignorar_dimensiones_sin_handler,
        )
        logger.info('Configuraciones sin conflictos')
        return
    manifiestos = manager.generar_variaciones_sinteticas(
        ruta_configuraciones=settings.configurations_dir,
        ruta_originales=settings.original_reports_dir,
        ruta_dataset=settings.dataset_dir,
        train=argumentos.train,
        validation=argumentos.validation,
        test=argumentos.test,
        ignorar_dimensiones_sin_handler=(
            argumentos.ignorar_dimensiones_sin_handler
        ),
    )
    logger.info(
        'Variantes sintéticas generadas',
        dimensiones=[handler.spec.id for handler in handlers],
        registros={
            nombre: len(registros)
            for nombre, registros in manifiestos.items()
        },
    )


if __name__ == '__main__':
    main()
