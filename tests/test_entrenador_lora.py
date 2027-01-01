import contextlib
import io
import json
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
    def test_objetivo_valida_y_tokeniza_todas_las_dimensiones(self):
        salida = {
            'conclusion': 'correcto',
            'fechas': 'incorrecto',
        }
        tokenizador = mock.Mock()
        tokenizador.return_value = {
            'input_ids': torch.tensor([[10, 11, 12]]),
        }
        validador = mock.Mock(side_effect=json.loads)
        entrenador = EntrenadorLoRA.__new__(EntrenadorLoRA)
        entrenador.tokenizador = tokenizador
        constructor = SimpleNamespace(
            formato_salida=SimpleNamespace(validar_salida=validador),
        )
        constructor.para = mock.Mock(return_value=constructor)
        entrenador.constructor_prompt = constructor

        objetivo = entrenador._objetivo({'salida': salida})

        constructor.para.assert_called_once_with(salida)
        validador.assert_called_once_with(json.dumps(salida, ensure_ascii=False))
        tokenizador.assert_called_once_with(
            '{"conclusion":"correcto","fechas":"incorrecto"}',
            return_tensors='pt',
            add_special_tokens=False,
        )
        self.assertTrue(torch.equal(objetivo, torch.tensor([10, 11, 12])))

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

    def test_sin_recorte_lanza_error_si_el_informe_supera_el_limite(self):
        class Tokenizador:
            eos_token_id = 0

            def __call__(self, texto, return_tensors=None, **kwargs):
                ids = [ord(caracter) for caracter in texto]
                return {'input_ids': torch.tensor([ids]) if return_tensors else ids}

            def apply_chat_template(self, mensajes, **kwargs):
                return self(mensajes[0]['content'], return_tensors='pt')

            def decode(self, ids, **kwargs):
                return ''.join(chr(int(i)) for i in ids)

        constructor = SimpleNamespace(
            formato_salida=SimpleNamespace(validar_salida=json.loads),
            mensajes=lambda informe: [{'content': informe}],
        )
        constructor.para = lambda dimension_ids: constructor
        entrenador = EntrenadorLoRA.__new__(EntrenadorLoRA)
        entrenador.tokenizador = Tokenizador()
        entrenador.constructor_prompt = constructor
        entrenador.max_tokens_prompt = 120
        caso = {'informe': 'largo.md', 'markdown': 'x' * 300, 'salida': {'a': 'b'}}

        with contextlib.redirect_stdout(io.StringIO()):
            entrenador.recortar_informes = True
            tokens, _ = entrenador.ejemplo_entrenamiento(caso)
            self.assertLessEqual(tokens.numel(), 120)

            entrenador.recortar_informes = False
            with self.assertRaisesRegex(ValueError, 'largo.md.*superan el máximo 120'):
                entrenador.ejemplo_entrenamiento(caso)

    def test_entrenar_restaura_use_cache_y_desactiva_gradient_checkpointing(self):
        entrenador = EntrenadorLoRA.__new__(EntrenadorLoRA)
        entrenador.epocas = 1
        entrenador.dispositivo = 'cpu'
        entrenador.modelo = SimpleNamespace(
            config=SimpleNamespace(use_cache=False),
            train=mock.Mock(),
            eval=mock.Mock(),
            gradient_checkpointing_disable=mock.Mock(),
        )
        entrenador.modelo_base = SimpleNamespace(
            config=SimpleNamespace(_name_or_path='modelo-simulado')
        )
        entrenador.optimizador = OptimizadorSimulado()

        with (
            mock.patch.object(
                entrenador,
                'ejemplo_entrenamiento',
                return_value=(torch.tensor([1]), torch.tensor([1])),
            ),
            mock.patch.object(entrenador, '_paso', return_value=torch.tensor(0.5)),
            mock.patch('ajuste_fino_informes_periciales.entrenador_lora.torch.cuda.is_available', return_value=False),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            entrenador.entrenar([{'informe': 'uno.md'}])

        entrenador.modelo.gradient_checkpointing_disable.assert_called_once()
        self.assertTrue(entrenador.modelo.config.use_cache)
        entrenador.modelo.eval.assert_called_once()

#Se ejecutan todos los test de la clase recien creada
if __name__ == '__main__':
    unittest.main()
