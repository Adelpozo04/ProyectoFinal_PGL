"""Política configurable de mezcla de dimensiones y tamaño del dataset sintético."""

from collections.abc import Collection
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self


class MixingConfig(BaseModel):
    """Define qué dimensiones pueden alterarse juntas en una variante.

    Una dimensión está *alterada* cuando la variante no conserva su categoría original.
    Las variantes con una sola dimensión alterada se permiten siempre, "mixing"
    decide sobre las que alteran dos o más:

    - "all": todas las dimensiones con todas;
    - "none": ninguna mezcla;
    - "groups": solo si las dimensiones alteradas caben en uno de los "groups".

    Es también el formato del bloque "combinations" opcional de cada informe, que
    restringe la política global sin poder ampliarla.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    mixing: Literal['all', 'none', 'groups'] = 'all'
    groups: tuple[tuple[str, ...], ...] = ()

    @model_validator(mode='after')
    def validar_grupos(self) -> Self:
        if self.mixing == 'groups' and not self.groups:
            raise ValueError("mixing='groups' necesita al menos un grupo en groups.")
        if self.mixing != 'groups' and self.groups:
            raise ValueError("groups solo se puede usar con mixing='groups'.")
        for grupo in self.groups:
            if len(grupo) < 2 or len(set(grupo)) != len(grupo):
                raise ValueError(
                    'Cada grupo debe tener al menos dos dimensiones distintas: '
                    f'{list(grupo)}.'
                )
        return self

    def permite(self, alteradas: Collection[str]) -> bool:
        """Indica si las dimensiones dadas pueden alterarse en una misma variante."""

        if len(alteradas) <= 1 or self.mixing == 'all':
            return True
        return any(set(alteradas) <= set(grupo) for grupo in self.groups)

    def sin_dimensiones(self, excluidas: Collection[str]) -> Self:
        """Devuelve la política sin las dimensiones que no se van a generar."""

        if self.mixing != 'groups':
            return self
        grupos = [
            [dimension_id for dimension_id in grupo if dimension_id not in excluidas]
            for grupo in self.groups
        ]
        grupos = [grupo for grupo in grupos if len(grupo) >= 2]
        return type(self)(**{
            **self.model_dump(),
            'mixing': 'groups' if grupos else 'none',
            'groups': grupos,
        })


class CombinationsConfig(MixingConfig):
    """Política global: añade a las mezclas el tamaño del dataset.

    Los máximos se aplican por split; "None" significa sin límite. Con un límite,
    cada cambio aparece al menos "min_per_change" veces en el split, o todas las
    disponibles si hay menos.
    """

    max_train: int | None = Field(default=None, ge=1)
    max_validation: int | None = Field(default=None, ge=1)
    max_test: int | None = Field(default=None, ge=1)
    min_per_change: int = Field(default=1, ge=1)
    seed: int = 42

    def limite(self, split: str) -> int | None:
        """Devuelve el máximo de variantes del split, o ``None`` si no hay límite."""

        return {
            'entrenamiento': self.max_train,
            'validacion': self.max_validation,
            'test': self.max_test,
        }[split]
