"""Selección equilibrada de combinaciones cuando el dataset tiene tamaño máximo."""

import random
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class OpcionVarianteDimension:
    """Representa una opción concreta de generación de una dimensión.

    Una categoría puede tener varias opciones identificadas. El identificador
    permite distinguirlas y conservar su trazabilidad.
    """

    categoria: str
    identificador: str | None = None


@dataclass(frozen=True)
class Combinacion:
    """Opción elegida para cada dimensión de un informe, aún sin generar texto."""

    archivo_original: str
    dimension_ids: tuple[str, ...]
    opciones: tuple[OpcionVarianteDimension, ...]
    alteradas: tuple[str, ...]

    @property
    def categorias(self) -> list[tuple[str, str]]:
        return [
            (dimension_id, opcion.categoria)
            for dimension_id, opcion in zip(self.dimension_ids, self.opciones)
        ]

    @property
    def cambios(self) -> list[tuple[str, ...]]:
        """Claves cuya presencia mínima se garantiza.

        Una variante identificada solo existe en su informe, por lo que cuenta como
        un cambio propio. El resto se agrupa por dimensión y categoría.
        """

        return [
            (dimension_id, opcion.categoria)
            if opcion.identificador is None
            else (
                dimension_id,
                opcion.categoria,
                opcion.identificador,
                self.archivo_original,
            )
            for dimension_id, opcion in zip(self.dimension_ids, self.opciones)
        ]


def seleccionar_combinaciones(
    combinaciones: list[Combinacion],
    limite: int | None,
    minimo: int,
    semilla: int,
) -> list[Combinacion]:
    """Reduce las combinaciones a "limite" sin perder ningún cambio.

    Primero cubre el mínimo de cada cambio y después completa el cupo repartiendo
    entre informes y equilibrando categorías. La semilla resuelve los empates, de modo
    que la selección es reproducible. Se conserva el orden de entrada.
    """

    if limite is None or len(combinaciones) <= limite:
        return list(combinaciones)

    orden = list(range(len(combinaciones)))
    random.Random(semilla).shuffle(orden)
    cambios = [combinacion.cambios for combinacion in combinaciones]
    categorias = [combinacion.categorias for combinacion in combinaciones]
    informes = [combinacion.archivo_original for combinacion in combinaciones]

    disponibles = Counter(cambio for lista in cambios for cambio in lista)
    faltan = Counter({
        cambio: min(minimo, cantidad)
        for cambio, cantidad in disponibles.items()
    })
    usos_cambio: Counter = Counter()
    usos_categoria: Counter = Counter()
    usos_informe: Counter = Counter()
    pendientes: dict[str, list[int]] = {}
    for indice in orden:
        pendientes.setdefault(informes[indice], []).append(indice)
    elegidas: list[int] = []

    def equilibrio(indice: int) -> tuple[int, int]:
        return (
            sum(usos_categoria[categoria] for categoria in categorias[indice]),
            sum(usos_cambio[cambio] for cambio in cambios[indice]),
        )

    def elegir(indice: int) -> None:
        informe = informes[indice]
        elegidas.append(indice)
        pendientes[informe].remove(indice)
        if not pendientes[informe]:
            del pendientes[informe]
        usos_informe[informe] += 1
        usos_categoria.update(categorias[indice])
        usos_cambio.update(cambios[indice])
        for cambio in cambios[indice]:
            faltan[cambio] -= 1

    while any(cantidad > 0 for cantidad in faltan.values()):
        elegir(min(
            (indice for lista in pendientes.values() for indice in lista),
            key=lambda indice: (
                -sum(faltan[cambio] > 0 for cambio in cambios[indice]),
                usos_informe[informes[indice]],
                equilibrio(indice),
            ),
        ))

    if len(elegidas) > limite:
        raise ValueError(
            f'el máximo de {limite} variantes no permite incluir {minimo} de cada '
            f'cambio; la selección necesita {len(elegidas)}. Aumenta el máximo o '
            'reduce min_per_change.'
        )

    while len(elegidas) < limite:
        informe = min(pendientes, key=lambda nombre: usos_informe[nombre])
        elegir(min(pendientes[informe], key=equilibrio))

    return [combinaciones[indice] for indice in sorted(elegidas)]
