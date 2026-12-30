"""Error que reúne los informes que superan el límite de tokens configurado."""


class LimiteTokensError(ValueError):
    """Agrupa por informe original los casos que no caben sin recortar."""

    def __init__(self, conteos: list[dict], maximo: int) -> None:
        self.maximo = maximo
        self.excedidos: dict[str, list[int]] = {}
        for conteo in conteos:
            informe = conteo['nombre'].rsplit('__', 1)[0]
            self.excedidos.setdefault(informe, []).append(conteo['total_tokens'])
        detalle = '\n'.join(
            f'- {informe}: hasta {max(tokens)} tokens ({len(tokens)} variantes)'
            for informe, tokens in sorted(
                self.excedidos.items(), key=lambda elemento: -max(elemento[1])
            )
        )
        super().__init__(
            f'{len(conteos)} casos de {len(self.excedidos)} informes superan el '
            f'límite de {maximo} tokens:\n{detalle}\n'
            'Aumenta el límite de tokens en .env, reduce esos informes o desactiva '
            'fail_on_token_limit.'
        )
