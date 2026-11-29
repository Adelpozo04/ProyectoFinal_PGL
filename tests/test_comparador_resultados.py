import contextlib
import io
import unittest
from unittest import mock

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from ajuste_fino_informes_periciales.datos import CargadorInformes
from ajuste_fino_informes_periciales.evaluacion import ComparadorResultados


class ComparadorResultadosTest(unittest.TestCase):
    def test_muestra_resumen_predicciones_y_matriz_para_varios_modelos(self):
        etiquetas = sorted(CargadorInformes.VALORES_PERMITIDOS)
        resultados = [
            {
                'id': 'caso-1',
                'esperada': etiquetas[0],
                'evaluacion': {CargadorInformes.CLAVE_EVALUACION: etiquetas[0]},
            },
            {
                'id': 'caso-2',
                'esperada': etiquetas[1],
                'evaluacion': {CargadorInformes.CLAVE_EVALUACION: etiquetas[0]},
            },
            {
                'id': 'caso-3',
                'esperada': etiquetas[2],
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
        comparador = ComparadorResultados(modelos)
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
        etiquetas = sorted(CargadorInformes.VALORES_PERMITIDOS)
        fila = {
            'id': 'caso',
            'esperada': etiquetas[0],
            'evaluacion': {CargadorInformes.CLAVE_EVALUACION: etiquetas[0]},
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
            ComparadorResultados(modelos)


if __name__ == '__main__':
    unittest.main()
