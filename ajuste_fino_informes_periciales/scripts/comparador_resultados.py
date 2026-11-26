from scripts.cargador_informes import CargadorInformes


class ComparadorResultados:
    """Resume y muestra los resultados del modelo base y del modelo ajustado con LoRA."""

    def __init__(self, resultados_base: list[dict], resultados_lora: list[dict]):
        self.resultados_base = resultados_base
        self.resultados_lora = resultados_lora

    @staticmethod
    def _acierta(fila: dict) -> bool:
        return (
            fila['evaluacion'] is not None
            and fila['evaluacion'][CargadorInformes.CLAVE_EVALUACION] == fila['esperada']
        )

    @classmethod
    def resumir(cls, resultados: list[dict], nombre: str) -> None:
        validas = sum(fila['evaluacion'] is not None for fila in resultados)
        aciertos = sum(cls._acierta(fila) for fila in resultados)
        print(
            f'{nombre}: {aciertos}/{len(resultados)} correctos; '
            f'JSON válido: {validas}/{len(resultados)}'
        )
        for valor in sorted(CargadorInformes.VALORES_PERMITIDOS):
            filas = [fila for fila in resultados if fila['esperada'] == valor]
            correctas = sum(cls._acierta(fila) for fila in filas)
            print(f'  {valor}: {correctas}/{len(filas)}')

    def mostrar(self) -> None:
        self.resumir(self.resultados_base, 'Modelo base + prompt engineering')
        self.resumir(self.resultados_lora, 'Modelo + LoRA')
        print('\nDetalle por caso:')
        for base, lora in zip(self.resultados_base, self.resultados_lora):
            print(
                '-', base['id'],
                '| esperado:', base['esperada'],
                '| base:', base['evaluacion'],
                '| LoRA:', lora['evaluacion'],
            )
