import contextlib
import io
import unittest

from scripts.prompt_tokens_stats import PromptTokensStats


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
    def mensajes(self, informe):
        return [
            {'role': 'system', 'content': 'Evalúa coherencia.'},
            {'role': 'user', 'content': informe},
        ]


class PromptTokensStatsTest(unittest.TestCase):
    def setUp(self):
        self.estadisticas = PromptTokensStats(
            TokenizadorSimulado(),
            ConstructorPromptSimulado(),
            'modelo-simulado',
        )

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

        texto = salida.getvalue()
        self.assertLess(texto.index('primero.md'), texto.index('inf_car'))
        self.assertLess(texto.index('segundo.md'), texto.index('inf_car'))
        self.assertIn('  1: primero.md', texto)
        self.assertIn('  2: segundo.md', texto)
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

        texto = salida.getvalue()
        self.assertIn('Estadísticas de tokens por sección:', texto)
        filas_tabla = [
            [valor.strip() for valor in linea.split('|')]
            for linea in texto.splitlines()
            if '|' in linea and not linea.startswith('-')
        ]
        self.assertIn(['Sección', 'Media', 'Mínimo', 'Máximo'], filas_tabla)
        for campo in ('informe', 'prompt', 'objetivo', 'total'):
            valores = [fila[f'{campo}_tokens'] for fila in conteos]
            media_esperada = sum(valores) / len(valores)
            self.assertIn([
                campo.capitalize(),
                f'{media_esperada:.2f}',
                str(min(valores)),
                str(max(valores)),
            ], filas_tabla)

    def test_muestra_sin_datos_si_no_hay_conteos(self):
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            self.estadisticas.mostrar([])

        self.assertIn(
            'Estadísticas de tokens por sección: sin datos',
            salida.getvalue(),
        )


if __name__ == '__main__':
    unittest.main()
