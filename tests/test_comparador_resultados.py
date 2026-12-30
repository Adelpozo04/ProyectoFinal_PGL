import contextlib
import io
import unittest
from unittest import mock

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from ajuste_fino_informes_periciales.dimensiones.conclusiones_data import (
    CONCLUSION_DIMENSION_ID,
    CONCLUSION_VALUES,
)
from ajuste_fino_informes_periciales.core import DimensionSpec
from ajuste_fino_informes_periciales.evaluacion import ComparadorResultados, Metricas


class ComparadorResultadosTest(unittest.TestCase):
    def test_muestra_resumen_predicciones_y_matriz_para_varios_modelos(self):
        etiquetas = sorted(CONCLUSION_VALUES)
        resultados = [
            {
                'id': 'caso-1',
                'esperada': {CONCLUSION_DIMENSION_ID: etiquetas[0]},
                'evaluacion': {CONCLUSION_DIMENSION_ID: etiquetas[0]},
            },
            {
                'id': 'caso-2',
                'esperada': {CONCLUSION_DIMENSION_ID: etiquetas[1]},
                'evaluacion': {CONCLUSION_DIMENSION_ID: etiquetas[0]},
            },
            {
                'id': 'caso-3',
                'esperada': {CONCLUSION_DIMENSION_ID: etiquetas[2]},
                'evaluacion': None,
            },
        ]
        modelos = [
            {
                'nombre_completo': 'Modelo de prueba',
                'abreviatura': 'Test A',
                'resultados': resultados,
            },
            {
                'nombre_completo': 'Otro modelo',
                'abreviatura': 'Test B',
                'resultados': resultados,
            },
        ]
        comparador = ComparadorResultados(
            modelos,
            [DimensionSpec(CONCLUSION_DIMENSION_ID, CONCLUSION_VALUES)],
        )
        salida = io.StringIO()
        self.addCleanup(plt.close, 'all')

        with (
            contextlib.redirect_stdout(salida),
            mock.patch('matplotlib.pyplot.show') as mostrar_figura,
        ):
            comparador.mostrar()

        texto = salida.getvalue()
        self.assertIn('Modelo de prueba (Test A): 1/3 correctos; JSON válido: 2/3', texto)
        self.assertIn(
            f'  {etiquetas[0]}: aciertos 1/1; predicciones 2/3',
            texto,
        )
        self.assertIn('Test B: sin JSON válido', texto)
        mostrar_figura.assert_called_once()

        figura = plt.gcf()
        self.assertEqual(len(figura.axes), 2)
        self.assertEqual(
            figura.axes[0].images[0].get_array().tolist(),
            [
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 0, 0],
            ],
        )
        self.assertEqual(figura.axes[0].get_title(), 'Modelo de prueba\n(Test A)')

    def test_rechaza_modelos_evaluados_con_casos_distintos(self):
        etiquetas = sorted(CONCLUSION_VALUES)
        fila = {
            'id': 'caso',
            'esperada': {CONCLUSION_DIMENSION_ID: etiquetas[0]},
            'evaluacion': {CONCLUSION_DIMENSION_ID: etiquetas[0]},
        }
        modelos = [
            {
                'nombre_completo': 'Modelo A',
                'abreviatura': 'A',
                'resultados': [fila],
            },
            {
                'nombre_completo': 'Modelo B',
                'abreviatura': 'B',
                'resultados': [{**fila, 'id': 'otro-caso'}],
            },
        ]

        with self.assertRaisesRegex(ValueError, 'mismos casos'):
            ComparadorResultados(
                modelos,
                [DimensionSpec(CONCLUSION_DIMENSION_ID, CONCLUSION_VALUES)],
            )

    def test_calcula_metricas_y_matrices_independientes_por_dimension(self):
        specs = [
            DimensionSpec('conclusion', ('correcto', 'incorrecto')),
            DimensionSpec('fechas', ('correcto', 'incorrecto')),
        ]
        filas = [
            {
                'id': 'caso-1',
                'esperada': {
                    'conclusion': 'correcto',
                    'fechas': 'correcto',
                },
                'evaluacion': {
                    'conclusion': 'correcto',
                    'fechas': 'correcto',
                },
            },
            {
                'id': 'caso-2',
                'esperada': {
                    'conclusion': 'incorrecto',
                    'fechas': 'correcto',
                },
                'evaluacion': {
                    'conclusion': 'correcto',
                    'fechas': 'correcto',
                },
            },
            {
                'id': 'caso-3',
                'esperada': {
                    'conclusion': 'incorrecto',
                    'fechas': 'incorrecto',
                },
                'evaluacion': None,
            },
        ]
        metricas = Metricas(specs)

        self.assertTrue(metricas.acierta(filas[1], 'fechas'))
        self.assertFalse(metricas.acierta(filas[1], 'conclusion'))
        self.assertTrue(metricas.acierta_todas(filas[0]))
        self.assertEqual(
            metricas.matriz_confusion(filas, 'conclusion'),
            [
                [1, 0, 0],
                [1, 0, 1],
                [0, 0, 0],
            ],
        )

        comparador = ComparadorResultados(
            [{
                'nombre_completo': 'Modelo multidimensional',
                'abreviatura': 'MULTI',
                'resultados': filas,
            }],
            specs,
        )
        salida = io.StringIO()
        self.addCleanup(plt.close, 'all')
        with (
            contextlib.redirect_stdout(salida),
            mock.patch('matplotlib.pyplot.show') as mostrar_figura,
        ):
            comparador.mostrar()

        texto = salida.getvalue()
        self.assertIn('Modelo multidimensional (MULTI): 1/3 correctos', texto)
        self.assertIn('conclusion: aciertos 1/3', texto)
        self.assertIn('fechas: aciertos 2/3', texto)
        self.assertIn('caso-1 | esperado:', texto)
        self.assertIn('\\"conclusion\\": \\"correcto\\"', texto)
        self.assertIn('\\"fechas\\": \\"correcto\\"', texto)
        self.assertEqual(mostrar_figura.call_count, 2)

    def test_mide_cada_dimension_solo_en_los_casos_que_la_etiquetan(self):
        valores = ('correcto', 'incorrecto')
        specs = [DimensionSpec(i, valores) for i in ('conclusion', 'fechas', 'indices')]
        filas = [
            {
                'id': 'completo',
                'esperada': {'conclusion': 'correcto', 'fechas': 'correcto'},
                'evaluacion': {'conclusion': 'correcto', 'fechas': 'incorrecto'},
            },
            {
                'id': 'parcial',
                'esperada': {'conclusion': 'correcto'},
                'evaluacion': {'conclusion': 'correcto'},
            },
            {
                'id': 'sobra-una-clave',
                'esperada': {'conclusion': 'correcto'},
                'evaluacion': {'conclusion': 'correcto', 'fechas': 'correcto'},
            },
        ]
        metricas = Metricas(specs)

        self.assertTrue(metricas.acierta_todas(filas[1]))
        self.assertFalse(metricas.salida_valida(filas[2]))
        self.assertEqual(sum(map(sum, metricas.matriz_confusion(filas, 'fechas'))), 1)
        with self.assertRaises(ValueError):
            metricas.valor_esperado(filas[1], 'fechas')

        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            ComparadorResultados(
                [{
                    'nombre_completo': 'Modelo',
                    'abreviatura': 'M',
                    'resultados': filas,
                }],
                specs,
            ).mostrar(mostrar_matrices=False)
        texto = salida.getvalue()
        self.assertIn('Modelo (M): 1/3 correctos', texto)
        self.assertIn('conclusion: aciertos 2/3', texto)
        self.assertIn('fechas: aciertos 0/1', texto)
        self.assertIn('indices: sin casos', texto)

    def test_rechaza_salida_parcial_y_la_contabiliza_como_invalida(self):
        specs = [
            DimensionSpec('conclusion', ('correcto', 'incorrecto')),
            DimensionSpec('fechas', ('correcto', 'incorrecto')),
        ]
        fila = {
            'id': 'caso',
            'esperada': {
                'conclusion': 'correcto',
                'fechas': 'correcto',
            },
            'evaluacion': {'conclusion': 'correcto'},
        }
        metricas = Metricas(specs)

        self.assertFalse(metricas.salida_valida(fila))
        self.assertEqual(
            metricas.obtener_prediccion(fila, 'conclusion'),
            Metricas.PREDICCION_INVALIDA,
        )


if __name__ == '__main__':
    unittest.main()
