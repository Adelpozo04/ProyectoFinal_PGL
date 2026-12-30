from collections.abc import Callable
from functools import wraps

from .config.settings import settings
from .core import DimensionHandler, DimensionSpec, PromptConstructor
from .dimensiones import (
    ConclusionConfigValidator,
    ConclusionSinteticGenerator,
    IndicesConfigValidator,
    IndicesSinteticGenerator,
    FechasConfigValidator,
    FechasSinteticGenerator,
    AntecedentesConfigValidator,
    AntecedentesSinteticGenerator,
    RegistroLinguisticoConfigValidator,
    RegistroLinguisticoSinteticGenerator,
)
from .dimensiones.conclusiones_data import (
    CONCLUSION_DIMENSION_ID,
    CONCLUSION_VALUES,
)
from .dimensiones.indices_data import INDICES_DIMENSION_ID, INDICES_VALUES

from .dimensiones.fechas_data import FECHA_DIMENSION_ID, FECHAS_VALUES

from .dimensiones.antecedentes_data import (
    ANTECEDENTES_DIMENSION_ID,
    ANTECEDENTES_VALUES,
)

from .dimensiones.registro_linguistico_data import (
    REGISTRO_LINGUISTICO_DIMENSION_ID,
    REGISTRO_LINGUISTICO_VALUES,
)

DimensionBuilder = Callable[['DimensionFactory'], DimensionHandler]


def dimension_builder(dimension_id: str) -> Callable[[DimensionBuilder], DimensionBuilder]:
    """Marca un método de factory con su identificador único de dimensión."""

    def decorar(funcion: DimensionBuilder) -> DimensionBuilder:
        @wraps(funcion)
        def envoltura(self: 'DimensionFactory') -> DimensionHandler:
            return funcion(self)

        envoltura.dimension_id = dimension_id  # type: ignore[attr-defined]
        return envoltura

    return decorar


class DimensionFactory:
    """Descubre y crea los handlers de dimensión registrados.

    Cada dimensión se declara con un único método decorado mediante
    ``@dimension_builder(id)``. El decorador permite descubrir los constructores por
    reflexión, de modo que ``CreateDimensions(None)`` pueda devolver automáticamente
    todas las dimensiones disponibles sin mantener una segunda lista paralela.

    El identificador del decorador debe coincidir con ``DimensionSpec.id``. No se
    admiten aliases: configuración, factory, manifiestos y código deben utilizar
    exactamente el mismo nombre. Esto evita que una misma dimensión pueda aparecer con
    varias escrituras distintas y facilita la depuración.

    Añadir una dimensión requiere únicamente implementar su método constructor y
    marcarlo. ``DimensionFactory`` detecta duplicados al construir el catálogo y
    mantiene el orden lexicográfico del identificador para que la generación sea
    determinista.
    """

    def _constructores(self) -> dict[str, DimensionBuilder]:
        constructores: dict[str, DimensionBuilder] = {}
        for nombre in dir(type(self)):
            candidato = getattr(type(self), nombre)
            dimension_id = getattr(candidato, 'dimension_id', None)
            if dimension_id is None:
                continue
            if dimension_id in constructores:
                raise ValueError(
                    f'Hay varios constructores para la dimensión {dimension_id!r}.'
                )
            constructores[dimension_id] = candidato
        return constructores

    def _constructor(self, dimension_id: str) -> DimensionBuilder:
        constructores = self._constructores()
        try:
            return constructores[dimension_id]
        except KeyError as error:
            disponibles = ', '.join(constructores)
            raise ValueError(
                f'No existe un constructor para la dimensión {dimension_id!r}. '
                f'Disponibles: {disponibles}.'
            ) from error

    def CreateDimension(self, dimension_id: str) -> DimensionHandler:
        """Crea el handler asociado al identificador exacto indicado."""

        handler = self._constructor(dimension_id)(self)
        if handler.spec.id != dimension_id:
            raise ValueError(
                f'El constructor de {dimension_id!r} creó la dimensión '
                f'{handler.spec.id!r}.'
            )
        return handler

    def CreateDimensions(
        self,
        dimension_ids: list[str] | None = None,
    ) -> list[DimensionHandler]:
        """Crea dimensiones explícitas o todas las dimensiones descubiertas.

        La lista proporcionada conserva su orden, pero rechaza identificadores
        repetidos. Con ``None`` se crean todos los constructores decorados.
        """

        if dimension_ids is not None and len(set(dimension_ids)) != len(
            dimension_ids
        ):
            raise ValueError('No se pueden solicitar dimensiones repetidas.')
        ids = (
            sorted(self._constructores())
            if dimension_ids is None
            else dimension_ids
        )
        return [self.CreateDimension(dimension_id) for dimension_id in ids]

    @dimension_builder(CONCLUSION_DIMENSION_ID)
    def create_conclusiones(self) -> DimensionHandler:
        """Construye el handler de coherencia de conclusiones."""

        spec = DimensionSpec(
            id=CONCLUSION_DIMENSION_ID,
            valores_permitidos=CONCLUSION_VALUES,
            prioridad=10,
        )
        return DimensionHandler(
            spec=spec,
            config_validator=ConclusionConfigValidator(),
            variant_generator=ConclusionSinteticGenerator(),
            prompt_constructor=PromptConstructor(
                settings.prompts_dir / 'conclusion_prompt.yaml',
                spec,
            ),
        )

    @dimension_builder(INDICES_DIMENSION_ID)
    def create_indices(self) -> DimensionHandler:
        """Construye el handler de orden y coherencia de índices."""

        spec = DimensionSpec(
            id=INDICES_DIMENSION_ID,
            valores_permitidos=INDICES_VALUES,
            prioridad=50,
        )
        return DimensionHandler(
            spec=spec,
            config_validator=IndicesConfigValidator(),
            variant_generator=IndicesSinteticGenerator(),
            prompt_constructor=PromptConstructor(
                settings.prompts_dir / 'indices_prompt.yaml',
                spec,
            ),
        )

    @dimension_builder(FECHA_DIMENSION_ID)
    def create_fechas(self) -> DimensionHandler:
        """Construye el handler de orden y coherencia de fechas."""

        spec = DimensionSpec(
            id=FECHA_DIMENSION_ID,
            valores_permitidos=FECHAS_VALUES,
            prioridad=20,
        )
        return DimensionHandler(
            spec=spec,
            config_validator=FechasConfigValidator(),
            variant_generator=FechasSinteticGenerator(),
            prompt_constructor=PromptConstructor(
                settings.prompts_dir / 'fechas_prompt.yaml',
                spec,
            ),
        )

    @dimension_builder(ANTECEDENTES_DIMENSION_ID)
    def create_antecedentes(self) -> DimensionHandler:
        """Construye el handler de contextualización de antecedentes."""

        spec = DimensionSpec(
            id=ANTECEDENTES_DIMENSION_ID,
            valores_permitidos=ANTECEDENTES_VALUES,
            prioridad=30,
        )
        return DimensionHandler(
            spec=spec,
            config_validator=AntecedentesConfigValidator(),
            variant_generator=AntecedentesSinteticGenerator(),
            prompt_constructor=PromptConstructor(
                settings.prompts_dir / 'antecedentes_prompt.yaml',
                spec,
            ),
        )

    @dimension_builder(REGISTRO_LINGUISTICO_DIMENSION_ID)
    def create_registro_linguistico(self) -> DimensionHandler:
        """Construye el handler de adecuación del registro lingüístico."""

        spec = DimensionSpec(
            id=REGISTRO_LINGUISTICO_DIMENSION_ID,
            valores_permitidos=REGISTRO_LINGUISTICO_VALUES,
            prioridad=40,
        )
        return DimensionHandler(
            spec=spec,
            config_validator=RegistroLinguisticoConfigValidator(),
            variant_generator=RegistroLinguisticoSinteticGenerator(),
            prompt_constructor=PromptConstructor(
                settings.prompts_dir / 'registro_linguistico_prompt.yaml',
                spec,
            ),
        )