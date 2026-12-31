import contextlib
import io
import logging
import tempfile
import unittest
from pathlib import Path

from ajuste_fino_informes_periciales.utils.logger import logger
from ajuste_fino_informes_periciales.utils.prompt_tokens_stats import PromptTokensStats


class TokenizadorSimulado:
    pad_token_id = 0

    def __call__(self, texto, **kwargs):
        return {'input_ids': list(texto)}

    def apply_chat_template(self, mensajes, tokenize=True, **kwargs):
        texto = '\n'.join(mensaje['content'] for mensaje in mensajes) + '\nassistant:'
        if not tokenize:
            return texto
        return {'input_ids': [list(texto)]}


class ConstructorPromptSimulado:
    def para(self, dimension_ids):
        return self

    def mensajes(self, informe):
        return [
            {'role': 'system', 'content': 'Evalúa coherencia.'},
            {'role': 'user', 'content': informe},
        ]


class PromptTokensStatsTest(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self._tmp_dir.name)
        self._prev_log_dir = logger.log_dir
        self._prev_global_log_file = (
            logger.global_log_path.name if logger.global_log_path else None
        )
        self._prev_level = logging.getLevelName(logger._logger.level)
        logger.close()
        logger.setup_logger('DEBUG', log_dir=self.log_dir, global_log_file='ALL_LOGS')

        self.estadisticas = PromptTokensStats(
            TokenizadorSimulado(),
            ConstructorPromptSimulado(),
            'modelo-simulado',
        )

    def tearDown(self):
        logger.close()
        logger.setup_logger(
            self._prev_level,
            log_dir=self._prev_log_dir,
            global_log_file=self._prev_global_log_file,
        )
        self._tmp_dir.cleanup()

    def test_cuenta_componentes_y_total_incluyendo_token_eos(self):
        casos = [{
            'informe': 'informe-uno.md',
            'path': 'informe-uno.md',
            'markdown': 'Línea uno\nLínea dos',
            'salida': {'evaluacion_conclusiones': 'correcto'},
        }]

        conteo = self.estadisticas.contar(casos)[0]

        self.assertEqual(conteo['informe_caracteres'], 19)
        self.assertEqual(conteo['informe_lineas'], 2)
        self.assertEqual(conteo['informe_tokens'], 19)
        self.assertEqual(conteo['total_caracteres'], sum(
            conteo[f'{campo}_caracteres']
            for campo in ('prompt', 'objetivo')
        ))
        self.assertEqual(conteo['total_lineas'], sum(
            conteo[f'{campo}_lineas']
            for campo in ('prompt', 'objetivo')
        ))
        self.assertEqual(conteo['total_tokens'], sum(
            conteo[f'{campo}_tokens']
            for campo in ('prompt', 'objetivo')
        ) + 1)

    def test_muestra_nombres_antes_de_la_tabla_con_indices(self):
        conteos = self.estadisticas.contar([
            {
                'informe': 'primero.md',
                'path': 'primero.md',
                'markdown': 'A',
                'salida': {'evaluacion_conclusiones': 'correcto'},
            },
            {
                'informe': 'segundo.md',
                'path': 'segundo.md',
                'markdown': 'B',
                'salida': {'evaluacion_conclusiones': 'incorrecto'},
            },
        ])
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            self.estadisticas.mostrar(conteos)

        self.assertEqual(salida.getvalue(), '')
        texto = (self.log_dir / 'tokens_stats.log').read_text(encoding='utf-8')
        self.assertLess(texto.index('primero.md'), texto.index('inf_car'))
        self.assertLess(texto.index('segundo.md'), texto.index('inf_car'))
        self.assertIn('1: primero.md', texto)
        self.assertIn('2: segundo.md', texto)
        self.assertIn('inf_car', texto)

    def test_muestra_media_minimo_y_maximo_de_tokens_por_seccion(self):
        conteos = self.estadisticas.contar([
            {
                'informe': 'primero.md',
                'path': 'primero.md',
                'markdown': 'A',
                'salida': {'evaluacion_conclusiones': 'correcto'},
            },
            {
                'informe': 'segundo.md',
                'path': 'segundo.md',
                'markdown': 'BBB',
                'salida': {'evaluacion_conclusiones': 'incorrecto'},
            },
        ])
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            self.estadisticas.mostrar(conteos)

        self.assertEqual(salida.getvalue(), '')
        texto = (self.log_dir / 'tokens_stats.log').read_text(encoding='utf-8')
        self.assertIn('Estadísticas de tokens por sección:', texto)
        lineas_con_tabla = [linea for linea in texto.splitlines() if '|' in linea]
        self.assertTrue(any(
            all(campo in linea for campo in ('Sección', 'Media', 'Mínimo', 'Máximo'))
            for linea in lineas_con_tabla
        ))
        for campo in ('informe', 'prompt', 'objetivo', 'total'):
            valores = [fila[f'{campo}_tokens'] for fila in conteos]
            media_esperada = sum(valores) / len(valores)
            self.assertTrue(any(
                all(valor in linea for valor in (
                    campo.capitalize(),
                    f'{media_esperada:.2f}',
                    str(min(valores)),
                    str(max(valores)),
                ))
                for linea in lineas_con_tabla
            ))

    def test_muestra_sin_datos_si_no_hay_conteos(self):
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            self.estadisticas.mostrar([])

        self.assertEqual(salida.getvalue(), '')
        texto = (self.log_dir / 'tokens_stats.log').read_text(encoding='utf-8')
        self.assertIn('Estadísticas de tokens sin datos', texto)

#Se ejecutan todos los test de la clase recien creada
if __name__ == '__main__':
    unittest.main()
