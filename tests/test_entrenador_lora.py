import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from ajuste_fino_informes_periciales.entrenador_lora import EntrenadorLoRA


class ModeloSimulado:
    def train(self):
        pass

    def eval(self):
        pass


class OptimizadorSimulado:
    def zero_grad(self, **kwargs):
        pass


class EntrenadorLoRATest(unittest.TestCase):
    def test_muestra_duracion_por_informe_y_estimacion_restante(self):
        entrenador = EntrenadorLoRA.__new__(EntrenadorLoRA)
        entrenador.epocas = 1
        entrenador.dispositivo = 'cpu'
        entrenador.modelo = ModeloSimulado()
        entrenador.modelo_base = SimpleNamespace(
            config=SimpleNamespace(_name_or_path='modelo-simulado')
        )
        entrenador.optimizador = OptimizadorSimulado()
        casos = [
            {'informe': 'primero.md'},
            {'informe': 'segundo.md'},
        ]
        tiempos = iter([0, 0, 3, 3, 3, 7, 7])
        salida = io.StringIO()

        with (
            mock.patch.object(
                entrenador,
                'ejemplo_entrenamiento',
                return_value=(torch.tensor([1]), torch.tensor([1])),
            ),
            mock.patch.object(entrenador, '_paso', return_value=torch.tensor(1.0)),
            mock.patch('ajuste_fino_informes_periciales.entrenador_lora.time.perf_counter', side_effect=tiempos),
            mock.patch('ajuste_fino_informes_periciales.entrenador_lora.torch.cuda.is_available', return_value=False),
            contextlib.redirect_stdout(salida),
        ):
            entrenador.entrenar(casos)

        texto = salida.getvalue()
        self.assertIn('Modelo en entrenamiento: modelo-simulado', texto)
        self.assertIn('Procesando informe 1/2 (época 1/1)', texto)
        self.assertNotIn('primero.md', texto)
        self.assertNotIn('segundo.md', texto)
        self.assertIn(
            'Informe 1/2 terminado en 00:00:03. '
            'Progreso 1/2; tiempo restante estimado: 00:00:03',
            texto,
        )
        self.assertIn(
            'Informe 2/2 terminado en 00:00:04. '
            'Progreso 2/2; tiempo restante estimado: 00:00:00',
            texto,
        )

#Se ejecutan todos los test de la clase recien creada
if __name__ == '__main__':
    unittest.main()
