import argparse
from pathlib import Path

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
    return parser


def main() -> None:
    argumentos = create_parser().parse_args()
    factory = DimensionFactory()
    handlers = factory.CreateDimensions(argumentos.dimensions)
    manager = GeneradorManager(handlers)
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
