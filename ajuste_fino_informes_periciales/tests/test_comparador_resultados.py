import contextlib
import io
import unittest
from unittest import mock

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from scripts.cargador_informes import CargadorInformes
from scripts.comparador_resultados import ComparadorResultados


class ComparadorResultadosTest(unittest.TestCase):
    """
    Pruebas unitarias para la clase CargadorInformes.
    """

    def test_muestra_resumen_predicciones_y_matriz_para_varios_modelos(self):

        #Establecemos los outputs que consideramos como aceptados en la prediccion de informes
        etiquetas = sorted(CargadorInformes.VALORES_PERMITIDOS)

        #Nos creamos distintos casos sobre los que aplicar el test
        resultados = [
            #Caso en el que la etiqueta esta bien predicha
            {
                'id': 'caso-1',
                'esperada': etiquetas[0],
                'evaluacion': {CargadorInformes.CLAVE_EVALUACION: etiquetas[0]},
            },
            #Caso en el que la etiqueta esta incorrectamente predicha
            {
                'id': 'caso-2',
                'esperada': etiquetas[1],
                'evaluacion': {CargadorInformes.CLAVE_EVALUACION: etiquetas[0]},
            },
            #Caso en el que la etiqueta no ha sido predicha
            {
                'id': 'caso-3',
                'esperada': etiquetas[2],
                'evaluacion': None,
            },
        ]

        #Establecimiento de los modelos que deben predecir los distintos informes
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

        #Hacemos uso del comparador para ver el desempeño de ambos modelos
        comparador = ComparadorResultados(modelos)
        #Capturamos los prints que ha realizado el programa
        salida = io.StringIO()
        #Establecemos la funcion que se ejecutara al final del test, en este caso cerrar las figuras abiertas
        self.addCleanup(plt.close, 'all')

        with (
            #Redirigimos las salidas del print a la estructura de captura declarada anteriormente
            contextlib.redirect_stdout(salida), 
            #Nos permite ignorar la llamada a ciertas funciones para en su lugar registrar que se llevaron a cabo, en nuestro caso es para
            # evitar la creacion de las graficas con pyplot
            mock.patch('matplotlib.pyplot.show') as mostrar_figura, 
        ):

            #Ejecutamos el comparador y capturamos su salida
            comparador.mostrar()

        texto = salida.getvalue()

        #Comprobacion de que en efecto se ha detectado un test correto y 2 validos en el modelo A
        self.assertIn('Modelo de prueba (Test A): 1/3 correctos; JSON válido: 2/3', texto)

        #Comprobacion de que los datos sobre las etiquetas se muestran correctamente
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

#Se ejecutan todos los test de la clase recien creada
if __name__ == '__main__':
    unittest.main()
