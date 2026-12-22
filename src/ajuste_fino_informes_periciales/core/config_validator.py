"""Validación estructural reutilizable para configuraciones de dimensiones."""

from typing import Any


class ConfigValidator:
    """Valida la forma básica de un bloque de configuración dimensional.

    Esta clase implementa únicamente reglas independientes del dominio:

    - el bloque recibido debe ser un objeto JSON;
    - todos los ``campos_requeridos`` deben estar presentes;
    - si se define ``campos_permitidos``, no se aceptan claves adicionales;
    - el objeto se devuelve como una copia para que el resto del pipeline pueda
      normalizarlo sin modificar el diccionario cargado originalmente.

    No valida tipos, categorías ni relaciones semánticas. Esas reglas pertenecen a una
    subclase específica, como el validador de conclusiones. Esta separación evita que
    el core conozca nombres de campos o categorías de una dimensión concreta.

    ``campos_permitidos=None`` habilita un modo extensible en el que se comprueban
    únicamente los campos requeridos. Si una dimensión quiere un contrato cerrado,
    debe proporcionar la tupla completa de campos permitidos.
    """

    def __init__(
        self,
        campos_requeridos: tuple[str, ...],
        campos_permitidos: tuple[str, ...] | None = None,
    ) -> None:
        """Configura el contrato estructural de una dimensión.

        Parámetros:
            campos_requeridos: claves que deben existir en el bloque. Los duplicados
                se eliminan conservando el primer orden.
            campos_permitidos: conjunto completo de claves admitidas. Si se omite,
                cualquier clave adicional es aceptada.

        Atributos:
            campos_requeridos: tupla normalizada utilizada durante la validación.
            campos_permitidos: tupla normalizada o ``None`` para contrato abierto.
        """

        self.campos_requeridos = tuple(dict.fromkeys(campos_requeridos))
        self.campos_permitidos = (
            tuple(dict.fromkeys(campos_permitidos))
            if campos_permitidos is not None
            else None
        )

    def validar(self, datos: Any) -> dict:
        """Comprueba la estructura y devuelve una copia del bloque.

        Parámetros:
            datos: valor leído del campo de una dimensión en el JSON de configuración.

        Devuelve:
            Un ``dict`` nuevo con los mismos valores. El contenedor original no se
            modifica por esta validación estructural.

        Excepciones:
            ValueError: si ``datos`` no es un objeto, faltan campos o aparecen campos
                no permitidos.

        Las subclases deben llamar primero a ``super().validar(datos)`` y trabajar
        sobre el diccionario devuelto antes de aplicar conversiones o validaciones
        semánticas adicionales.
        """

        if not isinstance(datos, dict):
            raise ValueError('La configuración de una dimensión debe ser un objeto JSON.')

        ausentes = set(self.campos_requeridos) - set(datos)
        if ausentes:
            raise ValueError(
                f'Faltan campos requeridos: {", ".join(sorted(ausentes))}.'
            )

        if self.campos_permitidos is not None:
            desconocidos = set(datos) - set(self.campos_permitidos)
            if desconocidos:
                raise ValueError(
                    f'Campos no permitidos: {", ".join(sorted(desconocidos))}.'
                )

        return dict(datos)
