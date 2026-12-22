import shutil
from pathlib import Path

from ajuste_fino_informes_periciales.utils.logger import logger


def limpiar_datos(ruta_dataset: Path) -> None:
    ruta_dataset = ruta_dataset.resolve()
    rutas_eliminadas = []

    for nombre_carpeta in ('sinteticos', 'generados'):
        ruta_carpeta = ruta_dataset / nombre_carpeta
        if ruta_carpeta.exists():
            shutil.rmtree(ruta_carpeta)
            rutas_eliminadas.append(ruta_carpeta)

    for nombre in ('entrenamiento.json', 'validacion.json', 'test.json'):
        ruta_manifest = ruta_dataset / nombre
        if ruta_manifest.exists():
            ruta_manifest.unlink()
            rutas_eliminadas.append(ruta_manifest)

    if rutas_eliminadas:
        for ruta in rutas_eliminadas:
            logger.info('Dato generado eliminado', ruta=ruta)
    else:
        logger.info('No había datos generados que limpiar')


def main() -> None:
    base = Path(__file__).resolve().parent
    limpiar_datos(base / 'datos' / 'informes')


if __name__ == '__main__':
    main()
