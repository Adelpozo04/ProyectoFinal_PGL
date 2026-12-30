import json
import tempfile
import unittest
from pathlib import Path

from ajuste_fino_informes_periciales.core import DimensionSpec
from ajuste_fino_informes_periciales.evaluacion import InformeHtml


class InformeHtmlTest(unittest.TestCase):
    def test_genera_json_y_html_con_dimensiones_configuradas(self):
        dimensiones = [
            DimensionSpec(id='conclusion', valores_permitidos=('correcto', 'incorrecto')),
            DimensionSpec(id='fechas', valores_permitidos=('válidas', 'inválidas')),
        ]
        modelos = [
            {
                'nombre_completo': 'Modelo <base>',
                'abreviatura': 'BASE',
                'resultados': [
                    {
                        'id': 'sinteticos/informe.md',
                        'esperada': {
                            'conclusion': 'correcto',
                            'fechas': 'válidas',
                        },
                        'texto': '{"conclusion":"correcto","fechas":"válidas"}',
                        'evaluacion': {
                            'conclusion': 'correcto',
                            'fechas': 'válidas',
                        },
                        'error': None,
                    }
                ],
            }
        ]

        with tempfile.TemporaryDirectory() as temporal:
            ruta_html = Path(temporal) / 'informes' / 'informe.html'
            ruta_json, ruta_generada = InformeHtml(
                modelos,
                dimensiones,
            ).generar(ruta_html)

            self.assertEqual(ruta_generada, ruta_html.resolve())
            self.assertTrue(ruta_json.is_file())
            documento = json.loads(ruta_json.read_text(encoding='utf-8'))
            self.assertEqual(
                [dimension['id'] for dimension in documento['dimensiones']],
                ['conclusion', 'fechas'],
            )
            contenido = ruta_generada.read_text(encoding='utf-8')
            self.assertIn('Modelo &lt;base&gt;', contenido)
            self.assertIn('conclusion', contenido)
            self.assertIn('fechas', contenido)
            self.assertIn('Matrices de confusión', contenido)
            self.assertIn('data-target="case-0"', contenido)
            self.assertIn('Salida esperada', contenido)
            self.assertIn('Diagnóstico por dimensión', contenido)
            self.assertIn('Todas las dimensiones son correctas.', contenido)
            self.assertIn('<th>conclusion</th>', contenido)
            self.assertIn('Correcto</td>', contenido)

    def test_informe_omite_dimensiones_sin_etiqueta(self):
        dimensiones = [
            DimensionSpec(i, ('correcto', 'incorrecto'))
            for i in ('conclusion', 'antecedentes')
        ]
        modelos = [{
            'nombre_completo': 'Modelo',
            'abreviatura': 'M',
            'resultados': [{
                'id': 'informe.md',
                'esperada': {'conclusion': 'correcto'},
                'evaluacion': {'conclusion': 'correcto'},
                'texto': '{"conclusion":"correcto"}',
                'error': None,
            }],
        }]

        with tempfile.TemporaryDirectory() as temporal:
            ruta = Path(temporal) / 'informe.html'
            InformeHtml(modelos, dimensiones).generar(ruta)
            contenido = ruta.read_text(encoding='utf-8')

        self.assertIn(
            '<span>antecedentes</span><strong>sin casos</strong></li>', contenido
        )
        self.assertNotIn('<th>antecedentes</th>', contenido)
        self.assertNotIn('M · antecedentes', contenido)

    def test_usa_una_plantilla_externa_y_rechaza_marcadores_incompletos(self):
        dimension = DimensionSpec(
            id='conclusion',
            valores_permitidos=('correcto', 'incorrecto'),
        )
        modelos = [{
            'nombre_completo': 'Modelo base',
            'abreviatura': 'BASE',
            'resultados': [{
                'id': 'informe.md',
                'esperada': {'conclusion': 'correcto'},
                'evaluacion': {'conclusion': 'correcto'},
                'texto': '{"conclusion":"correcto"}',
                'error': None,
            }],
        }]

        with tempfile.TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            plantilla = raiz / 'plantilla.html'
            plantilla.write_text(
                '<h1>Plantilla externa</h1>{{GENERADO_EN}}{{DIMENSIONES}}'
                '{{RESUMENES}}{{MATRICES}}{{MENU_CASOS}}{{CASOS}}',
                encoding='utf-8',
            )
            ruta_html = raiz / 'salida.html'
            InformeHtml(modelos, [dimension], plantilla).generar(ruta_html)
            contenido = ruta_html.read_text(encoding='utf-8')
            self.assertIn('Plantilla externa', contenido)
            self.assertNotIn('{{RESUMENES}}', contenido)

            plantilla.write_text('<h1>Incompleta</h1>{{CASOS}}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'marcadores requeridos'):
                InformeHtml(modelos, [dimension], plantilla).generar(ruta_html)

    def test_modo_individual_oculta_comparacion_y_salida_esperada(self):
        dimension = DimensionSpec(
            id='conclusion',
            valores_permitidos=('correcto', 'incorrecto'),
        )
        modelos = [{
            'nombre_completo': 'Modelo ajustado',
            'abreviatura': 'LORA',
            'resultados': [{
                'id': 'informe.md',
                'esperada': {'conclusion': 'correcto'},
                'evaluacion': {'conclusion': 'correcto'},
                'texto': '{"conclusion":"correcto"}',
                'error': None,
            }],
        }]

        with tempfile.TemporaryDirectory() as temporal:
            ruta = Path(temporal) / 'informe.html'
            InformeHtml(
                modelos,
                [dimension],
                comparativo=False,
            ).generar(ruta)
            contenido = ruta.read_text(encoding='utf-8')

            self.assertIn('Resultado del modelo', contenido)
            self.assertNotIn('Salida esperada', contenido)
            self.assertNotIn('<strong>LORA</strong>', contenido)
            self.assertIn('Diagnóstico por dimensión', contenido)
            self.assertIn('<th>conclusion</th>', contenido)
            self.assertIn('<td>correcto</td>', contenido)
            self.assertIn('Correcto</td>', contenido)


if __name__ == '__main__':
    unittest.main()
