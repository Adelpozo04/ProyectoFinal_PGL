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


if __name__ == '__main__':
    unittest.main()
