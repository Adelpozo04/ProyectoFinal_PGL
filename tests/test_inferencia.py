import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from ajuste_fino_informes_periciales import train
from ajuste_fino_informes_periciales.config.input_config import InputConfig
from ajuste_fino_informes_periciales.evaluador_modelo import EvaluadorModelo
from ajuste_fino_informes_periciales.utils.constructor_prompt import ConstructorPrompt


class InferenciaTest(unittest.TestCase):
    def test_solo_inferencia_evalua_base_sin_entrenar(self):
        config = InputConfig(
            epochs=1,
            learning_rate=0.0001,
            output_tokens=200,
            model_temperature=0,
            lora_rank=8,
            lora_alpha=16,
            lora_dropout=0,
            offload_activations=True,
            evaluate_base=False,
            train_lora=True,
            evaluate_lora=True,
            regenerate_synthetic_data=False,
            show_confusion_matrices=False,
        )
        cargado = SimpleNamespace(
            modelo=object(),
            tokenizador=object(),
            modo_memoria='ram',
            dispositivo='cpu',
            max_tokens_prompt=1024,
        )
        with (
            mock.patch.object(sys, 'argv', ['train-lora', '--solo-inferencia']),
            mock.patch.object(train, 'cargar_input_config_con_fallback', return_value=config),
            mock.patch.object(train, 'preparar_datos', return_value=([], [])),
            mock.patch.object(train, 'ConstructorPrompt'),
            mock.patch.object(train, 'GestorModelo') as gestor,
            mock.patch.object(train, 'PromptTokensStats'),
            mock.patch.object(train, 'evaluar', return_value=[]) as evaluar,
            mock.patch.object(train, 'ComparadorResultados') as comparador,
            mock.patch.object(train, 'EntrenadorLoRA') as entrenador,
        ):
            gestor.return_value.cargar.return_value = cargado
            train.main()

        entrenador.assert_not_called()
        evaluar.assert_called_once()
        self.assertTrue(evaluar.call_args.kwargs['prompt_engineering'])
        self.assertFalse(evaluar.call_args.kwargs['configuracion'].train_lora)
        comparador.return_value.mostrar.assert_called_once()

    def test_registra_respuesta_y_error_de_validacion_por_caso(self):
        tokenizador = mock.Mock()
        tokenizador.pad_token_id = 0
        tokenizador.apply_chat_template.return_value.to.return_value = {
            'input_ids': torch.tensor([[1]]),
        }
        tokenizador.decode.side_effect = [
            '{"evaluacion_conclusiones":"correcto"}',
            'razonamiento sin JSON',
        ]
        modelo = mock.Mock()
        modelo.generate.return_value = torch.tensor([[1, 2]])
        constructor = ConstructorPrompt.__new__(ConstructorPrompt)
        constructor.mensajes = mock.Mock(return_value=[])
        evaluador = EvaluadorModelo(modelo, tokenizador, constructor, 'cpu')
        casos = [
            {'path': 'valido.md', 'markdown': 'informe', 'salida': {'evaluacion_conclusiones': 'correcto'}},
            {'path': 'invalido.md', 'markdown': 'informe', 'salida': {'evaluacion_conclusiones': 'incorrecto'}},
        ]
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            resultados = evaluador.evaluar_conjunto(casos)

        texto = salida.getvalue()
        self.assertIn('caso=valido.md', texto)
        self.assertIn('correcto', texto)
        self.assertIn('caso=invalido.md', texto)
        self.assertIn('razonamiento sin JSON', texto)
        self.assertIn('Respuesta no válida', texto)
        self.assertIn('Expecting value', texto)
        self.assertIsNone(resultados[0]['error'])
        self.assertIsNone(resultados[1]['evaluacion'])


if __name__ == '__main__':
    unittest.main()
