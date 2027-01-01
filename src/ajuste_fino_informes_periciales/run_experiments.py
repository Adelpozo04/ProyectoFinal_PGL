"""Lanzador en lote de experimentos llamando a ``train.py``.

Permite ejecutar múltiples configuraciones JSON de forma secuencial invocando
``python -m ajuste_fino_informes_periciales.train --config-file <ruta>`` para
cada archivo resuelto.

Formas de uso:
    1. Sin argumentos (usa las listas predefinidas en este archivo):
       ``python -m ajuste_fino_informes_periciales.run_experiments``

       Edita las constantes ``DIRECTORIOS_EXPERIMENTOS`` y ``RUTAS_EXPERIMENTOS``
       para definir qué directorios (buscados de forma recursiva) y qué archivos
       JSON concretos se ejecutarán por defecto.

    2. Indicando rutas, directorios o patrones por consola (ignora las listas
       predefinidas):
       ``python -m ajuste_fino_informes_periciales.run_experiments assets/experimentos/qwen_2_5_05B/train_all``
       ``python -m ajuste_fino_informes_periciales.run_experiments assets/experimentos/qwen_2_5_05B/base_10/base_10_fechas.json``

    3. Opciones útiles:
       - ``--continuar-si-falla``: sigue ejecutando los experimentos restantes
         aunque uno termine con error.

Comportamiento de resolución y deduplicación:
    - Cada directorio (tanto en ``DIRECTORIOS_EXPERIMENTOS`` como por consola)
      se recorre de forma recursiva buscando todos los archivos ``*.json`` en el
      propio directorio y en sus subdirectorios.
    - Todas las rutas resueltas se almacenan en un ``set`` de rutas absolutas
      (estructura sin duplicados) antes de iniciar cualquier ejecución, evitando
      que un mismo experimento se ejecute dos veces si aparece tanto en un
      directorio como en la lista de rutas explícitas.
    - Finalmente se ordenan lexicográficamente para garantizar un orden
      reproducible.
"""

import argparse
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

from .config.settings import settings

# Directorios cuyos archivos .json (incluyendo subdirectorios) se ejecutan
# cuando se invoca el script sin argumentos por consola.
DIRECTORIOS_EXPERIMENTOS: list[Path] = [
    Path('assets/experimentos/qwen_2_5_05B/base_10'),
    Path('assets/experimentos/qwen_2_5_05B/base_all')
    #Path('assets/experimentos/qwen_2_5_05B/train_all'),
]

# Rutas concretas a archivos .json que también se ejecutan por defecto cuando
# se invoca el script sin argumentos por consola.
RUTAS_EXPERIMENTOS: list[Path] = [
    #Path('assets/experimentos/qwen_2_5_05B/train_all_dimensions.json'),
    #Path('assets/experimentos/qwen_2_5_05B/train_all_fechas_conclusion_indices.json'),
]


def _resolver_ruta(ruta: Path) -> Path:
    ruta = ruta.expanduser()
    return ruta.resolve() if ruta.is_absolute() else (settings.project_root / ruta).resolve()


def recoger_experimentos(
    directorios: Iterable[Path] = (),
    rutas: Iterable[Path] = (),
) -> list[Path]:
    """Recoge archivos JSON desde directorios (recursivo) y rutas sin duplicados.

    Usa un ``set`` de rutas absolutas para eliminar duplicaciones antes de
    comenzar la ejecución y devuelve la lista ordenada de forma determinista.
    """
    unicas: set[Path] = set()

    for directorio in directorios:
        ruta_dir = _resolver_ruta(Path(directorio))
        if not ruta_dir.is_dir():
            raise FileNotFoundError(
                f'No existe el directorio de experimentos: {ruta_dir}'
            )
        for archivo in ruta_dir.rglob('*.json'):
            if archivo.is_file():
                unicas.add(archivo.resolve())

    for ruta in rutas:
        ruta_archivo = _resolver_ruta(Path(ruta))
        if not ruta_archivo.is_file():
            raise FileNotFoundError(
                f'No existe el archivo de configuración: {ruta_archivo}'
            )
        unicas.add(ruta_archivo)

    if not unicas:
        raise ValueError('No se encontraron archivos JSON de configuración.')
    return sorted(unicas)


def resolver_entradas_cli(entradas: list[str]) -> list[Path]:
    """Resuelve rutas, directorios (recursivos) o patrones glob recibidos por CLI."""
    directorios: list[Path] = []
    rutas: list[Path] = []

    for entrada in entradas:
        candidato = _resolver_ruta(Path(entrada))
        if candidato.is_dir():
            directorios.append(candidato)
        elif candidato.is_file():
            rutas.append(candidato)
        else:
            coincidencias = sorted(settings.project_root.glob(entrada))
            if not coincidencias:
                raise FileNotFoundError(
                    f'No se encontró el archivo, directorio o patrón: {entrada}'
                )
            for coincidencia in coincidencias:
                if coincidencia.is_dir():
                    directorios.append(coincidencia)
                elif coincidencia.is_file():
                    rutas.append(coincidencia)

    return recoger_experimentos(directorios=directorios, rutas=rutas)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Ejecuta varios experimentos llamando a train.py con cada config. '
            'Sin argumentos usa DIRECTORIOS_EXPERIMENTOS y RUTAS_EXPERIMENTOS.'
        )
    )
    parser.add_argument(
        'configs',
        nargs='*',
        help=(
            'Rutas a archivos JSON, directorios (recursivos) o patrones glob. '
            'Si se omite, se usan las listas predefinidas en el script.'
        ),
    )
    parser.add_argument(
        '--continuar-si-falla',
        action='store_true',
        help='Continúa con los siguientes experimentos aunque uno falle.',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    try:
        rutas = (
            resolver_entradas_cli(args.configs)
            if args.configs
            else recoger_experimentos(
                directorios=DIRECTORIOS_EXPERIMENTOS,
                rutas=RUTAS_EXPERIMENTOS,
            )
        )
    except (FileNotFoundError, ValueError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1

    resultados: list[tuple[Path, int, float]] = []
    inicio_global = time.perf_counter()

    for indice, ruta in enumerate(rutas, 1):
        print(
            f'\n[{indice}/{len(rutas)}] Ejecutando experimento: {ruta}',
            flush=True,
        )
        inicio = time.perf_counter()
        proceso = subprocess.run(
            [
                sys.executable,
                '-m',
                'ajuste_fino_informes_periciales.train',
                '--config-file',
                str(ruta),
            ],
            check=False,
        )
        duracion = time.perf_counter() - inicio
        resultados.append((ruta, proceso.returncode, duracion))
        estado = 'OK' if proceso.returncode == 0 else f'ERROR ({proceso.returncode})'
        print(
            f'[{indice}/{len(rutas)}] Finalizado {ruta.name}: {estado} '
            f'en {duracion:.2f}s',
            flush=True,
        )
        if proceso.returncode != 0 and not args.continuar_si_falla:
            break

    duracion_total = time.perf_counter() - inicio_global
    print('\n=== Resumen de ejecuciones ===', flush=True)
    for ruta, codigo, duracion in resultados:
        estado = 'OK' if codigo == 0 else f'ERROR ({codigo})'
        print(f'  - {ruta.name}: {estado} ({duracion:.2f}s)', flush=True)
    print(f'Tiempo total: {duracion_total:.2f}s', flush=True)

    return 0 if all(codigo == 0 for _, codigo, _ in resultados) else 1


if __name__ == '__main__':
    raise SystemExit(main())
