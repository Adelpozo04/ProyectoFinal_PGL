"""Interfaz común para estrategias de generación sintética."""

from abc import ABC, abstractmethod
from typing import Any


class SinteticGenerator(ABC):
    """Contrato que debe cumplir un generador de variantes dimensional.

    Un ``SinteticGenerator`` transforma el texto recibido para representar una
    categoría concreta, pero no decide:

    - cómo se combinan varias dimensiones;
    - en qué split se coloca la variante;
    - qué nombre o UID recibe;
    - dónde se escribe el archivo.

    Esas decisiones pertenecen al manager de generación. El generador solo debe
    aplicar la estrategia propia de su dimensión, por ejemplo sustituir una sección,
    intercambiar bloques o modificar fechas.

    Una implementación debe tratar ``contenido`` como entrada inmutable: no debe
    escribir sobre el original ni alterar archivos. Si modifica colecciones de la
    configuración, debe trabajar sobre una copia o asumir que recibió un objeto ya
    normalizado por su validador.
    """

    @abstractmethod
    def generar(
        self,
        contenido: str,
        configuracion: dict[str, Any],
        categoria: str,
    ) -> str:
        """Devuelve el Markdown que representa la categoría solicitada.

        Parámetros:
            contenido: texto del estado actual de la variante. Si varios generadores
                participan en una combinación, puede contener ya los cambios
                realizados por dimensiones anteriores.
            configuracion: bloque validado correspondiente exclusivamente a la
                dimensión de este generador.
            categoria: uno de los valores declarados en ``DimensionSpec``.

        Devuelve:
            Una cadena nueva con la modificación de esta dimensión. La categoría
            original puede devolver una copia o la propia cadena sin cambios.

        Excepciones:
            ValueError: la implementación debe usarla para categorías o
                configuraciones que no puede aplicar. El manager añadirá contexto del
                archivo, la dimensión y la categoría al propagar el error.
        """
