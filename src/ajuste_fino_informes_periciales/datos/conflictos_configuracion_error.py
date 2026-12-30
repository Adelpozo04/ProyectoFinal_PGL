"""Error que reúne los conflictos detectados en las configuraciones de los informes."""


class ConflictosConfiguracionError(ValueError):
    """Agrupa los cambios y mezclas que no se pueden aplicar a sus informes."""

    def __init__(self, problemas: list[str]) -> None:
        self.problemas = problemas
        super().__init__(
            f'Se han encontrado {len(problemas)} problemas en las configuraciones:\n'
            + '\n'.join(f'- {problema}' for problema in problemas)
            + '\nSi una mezcla es incompatible en un informe, limita sus groups en el '
            'bloque combinations de su JSON.'
        )
