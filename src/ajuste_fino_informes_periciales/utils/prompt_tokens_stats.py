import json

from .logger import logger


class PromptTokensStats:
    """Cuenta caracteres, líneas y tokens de informe, prompt, objetivo y total.

    El total suma el prompt y el objetivo e incluye un token EOS.
    """

    CAMPOS = ('informe', 'prompt', 'objetivo', 'total')
    METRICAS = ('caracteres', 'lineas', 'tokens')

    def __init__(self, tokenizador, constructor_prompt, nombre_modelo: str):
        self.tokenizador = tokenizador
        self.constructor_prompt = constructor_prompt
        self.nombre_modelo = nombre_modelo

    @staticmethod
    def _medir_texto(texto: str) -> dict[str, int]:
        return {
            'caracteres': len(texto),
            'lineas': len(texto.splitlines()),
        }

    def contar(self, casos: list[dict]) -> list[dict]:
        """Calcula métricas por caso usando el tokenizador y la plantilla del modelo."""
        conteos = []
        for indice, caso in enumerate(casos, 1):
            informe = caso['markdown']
            mensajes = self.constructor_prompt.para(caso['salida']).mensajes(informe)
            texto_prompt = self.tokenizador.apply_chat_template(
                mensajes,
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=False,
            )
            tokens_informe = self.tokenizador(
                informe,
                add_special_tokens=False,
            )['input_ids']
            tokens_prompt = self.tokenizador.apply_chat_template(
                mensajes,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors='pt',
                return_dict=True,
            )['input_ids'][0]
            texto_objetivo = json.dumps(
                caso['salida'],
                ensure_ascii=False,
                separators=(',', ':'),
            )
            tokens_objetivo = self.tokenizador(
                texto_objetivo,
                add_special_tokens=False,
            )['input_ids']

            fila = {
                'indice': indice,
                'nombre': caso.get('informe') or caso['path'],
            }
            for campo, texto, tokens in (
                ('informe', informe, tokens_informe),
                ('prompt', texto_prompt, tokens_prompt),
                ('objetivo', texto_objetivo, tokens_objetivo),
            ):
                for metrica, valor in self._medir_texto(texto).items():
                    fila[f'{campo}_{metrica}'] = valor
                fila[f'{campo}_tokens'] = len(tokens)

            for metrica in self.METRICAS:
                fila[f'total_{metrica}'] = sum(
                    fila[f'{campo}_{metrica}']
                    for campo in ('prompt', 'objetivo')
                )
            fila['total_tokens'] += 1
            conteos.append(fila)
        return conteos

    def mostrar(self, conteos: list[dict]) -> None:
        """Registra primero los nombres y después las tablas en ``tokens_stats.log``."""
        destino = {'log_file': 'tokens_stats', 'stdout': False}
        logger.info(f'Conteo de prompts con {self.nombre_modelo}:', **destino)
        logger.info('Informes:', **destino)
        for fila in conteos:
            logger.debug(f'  {fila["indice"]}: {fila["nombre"]}', **destino)

        logger.debug(
            'Columnas: inf=informe, pro=prompt, obj=objetivo, tot=total; '
            'car=caracteres, lin=líneas, tok=tokens.',
            **destino,
        )
        columnas = ['indice'] + [
            f'{campo}_{metrica}'
            for campo in self.CAMPOS
            for metrica in self.METRICAS
        ]
        encabezados = ['#'] + [
            f'{campo[:3]}_{metrica[:3]}'
            for campo in self.CAMPOS
            for metrica in self.METRICAS
        ]
        filas = [
            [str(conteo[columna]) for columna in columnas]
            for conteo in conteos
        ]
        anchos = [
            max(len(encabezado), *(len(fila[indice]) for fila in filas))
            if filas else len(encabezado)
            for indice, encabezado in enumerate(encabezados)
        ]
        logger.debug(
            ' | '.join(
                encabezado.rjust(ancho)
                for encabezado, ancho in zip(encabezados, anchos)
            ),
            **destino,
        )
        logger.debug('-+-'.join('-' * ancho for ancho in anchos), **destino)
        for fila in filas:
            logger.debug(
                ' | '.join(
                    valor.rjust(ancho)
                    for valor, ancho in zip(fila, anchos)
                ),
                **destino,
            )

        if not conteos:
            logger.info('Estadísticas de tokens sin datos', **destino)
            return
        logger.info('Estadísticas de tokens por sección:', **destino)
        encabezados = ['Sección', 'Media', 'Mínimo', 'Máximo']
        filas_estadisticas = []
        for campo in self.CAMPOS:
            valores = [fila[f'{campo}_tokens'] for fila in conteos]
            media = sum(valores) / len(valores)
            filas_estadisticas.append([
                campo.capitalize(),
                f'{media:.2f}',
                str(min(valores)),
                str(max(valores)),
            ])
        anchos = [
            max(len(encabezado), *(len(fila[indice]) for fila in filas_estadisticas))
            for indice, encabezado in enumerate(encabezados)
        ]
        logger.debug(
            ' | '.join(
                encabezado.ljust(ancho)
                for encabezado, ancho in zip(encabezados, anchos)
            ),
            **destino,
        )
        logger.debug('-+-'.join('-' * ancho for ancho in anchos), **destino)
        for fila in filas_estadisticas:
            logger.debug(
                ' | '.join(
                    valor.ljust(ancho)
                    for valor, ancho in zip(fila, anchos)
                ),
                **destino,
            )
