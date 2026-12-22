"""Compatibilidad temporal para el antiguo nombre del constructor."""

from ..dimension_factory import DimensionFactory
from .prompt_manager import PromptManager


class ConstructorPrompt(PromptManager):
    """Alias compatible que activa todas las dimensiones descubiertas."""

    def __init__(self):
        super().__init__(DimensionFactory().CreateDimensions())
