"""Definición inmutable del contrato público de una dimensión."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DimensionSpec:
    """Describe la identidad y las categorías admitidas por una dimensión.

    ``DimensionSpec`` es deliberadamente una estructura de datos, no un manager ni un
    validador. Su función es proporcionar una única fuente de verdad para:

    - el identificador utilizado en los JSON bajo ``dimensiones``;
    - las categorías que pueden aparecer como ``categoria_original`` y
      ``evaluacion_dimensiones``;
    - el orden en que se recorren las categorías durante el producto cartesiano.
    - la prioridad de ejecución al combinar cambios de varias dimensiones.

    La instancia es inmutable para evitar que una parte del pipeline cambie categorías
    o el identificador después de construir el handler. Las mismas cadenas deben
    utilizarse como nombres de campos de variante en la configuración; no existe una
    tabla de traducción entre categoría y clave.

    Atributos:
        id: Nombre canónico y único de la dimensión, por ejemplo ``conclusion``.
        valores_permitidos: Categorías aceptadas, en el orden deseado para generar
            combinaciones. El orden debe ser estable para que el reparto y los
            resultados sean reproducibles.
        prioridad: Orden relativo de generación. Los valores menores se ejecutan
            antes. Los empates se resuelven por ``id`` para mantener determinismo.

    En ``__post_init__`` se comprueban invariantes globales del contrato: identificador
    no vacío, al menos una categoría, ausencia de duplicados y categorías textuales no
    vacías. Las reglas que dependen del contenido de un informe pertenecen al
    validador de la dimensión concreta.
    """

    id: str
    valores_permitidos: tuple[str, ...]
    prioridad: int = 100

    def __post_init__(self) -> None:
        """Valida los invariantes mínimos antes de registrar la dimensión."""

        if not self.id.strip():
            raise ValueError('El id de una dimensión no puede estar vacío.')
        if isinstance(self.prioridad, bool) or not isinstance(self.prioridad, int):
            raise ValueError(
                f'La prioridad de la dimensión {self.id!r} debe ser un entero.'
            )
        if not self.valores_permitidos:
            raise ValueError(f'La dimensión {self.id!r} necesita valores permitidos.')
        if len(set(self.valores_permitidos)) != len(self.valores_permitidos):
            raise ValueError(
                f'La dimensión {self.id!r} contiene valores permitidos duplicados.'
            )
        if any(
            not isinstance(valor, str) or not valor.strip()
            for valor in self.valores_permitidos
        ):
            raise ValueError(
                f'La dimensión {self.id!r} contiene valores permitidos inválidos.'
            )
