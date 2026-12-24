import contextlib
import io
import json
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from ajuste_fino_informes_periciales import train
from ajuste_fino_informes_periciales.config.input_config import InputConfig
from ajuste_fino_informes_periciales.dimension_factory import DimensionFactory
from ajuste_fino_informes_periciales.evaluador_modelo import EvaluadorModelo
from ajuste_fino_informes_periciales.utils.prompt_manager import PromptManager


class InferenciaTest(unittest.TestCase):
    def test_directrices_no_imitan_la_estructura_json_de_salida(self):
        manager = PromptManager(DimensionFactory().CreateDimensions())

        mensajes = manager.mensajes('Informe de prueba.')
        sistema = mensajes[0]['content']

        self.assertNotIn('"conclusion": {', sistema)
        self.assertNotIn('"indices": {', sistema)
        self.assertIn('Dimensión conclusion\nObjetivo:', sistema)
        self.assertIn('Dimensión indices\nObjetivo:', sistema)
        self.assertNotIn('- - Dimensión', sistema)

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
        casos_entrenamiento = [{'id': 'entrenamiento'}]
        casos_validacion = [{'id': 'validacion'}]
        with (
            mock.patch.object(sys, 'argv', ['train-lora', '--solo-inferencia']),
            mock.patch.object(train, 'cargar_input_config_con_fallback', return_value=config),
            mock.patch.object(
                train,
                'preparar_datos',
                return_value=(casos_entrenamiento, casos_validacion),
            ),
            mock.patch.object(train, 'PromptManager'),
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
        self.assertIs(evaluar.call_args.args[4], casos_validacion)
        self.assertFalse(evaluar.call_args.kwargs['configuracion'].train_lora)
        comparador.return_value.mostrar.assert_called_once()

    def test_limita_casos_de_validacion_para_la_evaluacion(self):
        config = InputConfig(
            epochs=1,
            learning_rate=0.0001,
            output_tokens=200,
            model_temperature=0,
            lora_rank=8,
            lora_alpha=16,
            lora_dropout=0,
            offload_activations=True,
            evaluate_base=True,
            train_lora=False,
            evaluate_lora=False,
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
        validacion = [
            {'id': 'validacion-1'},
            {'id': 'validacion-2'},
            {'id': 'validacion-3'},
        ]
        with (
            mock.patch.object(
                sys,
                'argv',
                [
                    'train-lora',
                    '--solo-inferencia',
                    '--max-archivos-validacion',
                    '2',
                ],
            ),
            mock.patch.object(train, 'cargar_input_config_con_fallback', return_value=config),
            mock.patch.object(
                train,
                'preparar_datos',
                return_value=([], validacion),
            ),
            mock.patch.object(train, 'PromptManager'),
            mock.patch.object(train, 'GestorModelo') as gestor,
            mock.patch.object(train, 'PromptTokensStats'),
            mock.patch.object(train, 'evaluar', return_value=[]) as evaluar,
            mock.patch.object(train, 'ComparadorResultados'),
        ):
            gestor.return_value.cargar.return_value = cargado
            train.main()

        self.assertEqual(evaluar.call_args.args[4], validacion[:2])
        self.assertEqual(len(validacion), 3)

    def test_rechaza_limite_de_validacion_invalido(self):
        parser = train.create_parser()

        with self.assertRaises(SystemExit):
            parser.parse_args(['--max-archivos-validacion', '0'])

    def test_registra_respuesta_y_error_de_validacion_por_caso(self):
        tokenizador = mock.Mock()
        tokenizador.pad_token_id = 0
        tokenizador.apply_chat_template.return_value.to.return_value = {
            'input_ids': torch.tensor([[1]]),
        }
        tokenizador.decode.side_effect = [
            '{"conclusion":"correcto","fechas":"incorrecto"}',
            'razonamiento sin JSON',
        ]
        modelo = mock.Mock()
        modelo.generate.return_value = torch.tensor([[1, 2]])
        constructor = SimpleNamespace(
            formato_salida=SimpleNamespace(validar_salida=json.loads),
        )
        constructor.mensajes = mock.Mock(return_value=[])
        evaluador = EvaluadorModelo(modelo, tokenizador, constructor, 'cpu')
        casos = [
            {
                'path': 'valido.md',
                'markdown': 'informe',
                'salida': {'conclusion': 'correcto', 'fechas': 'incorrecto'},
            },
            {
                'path': 'invalido.md',
                'markdown': 'informe',
                'salida': {'conclusion': 'incorrecto', 'fechas': 'correcto'},
            },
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
        self.assertEqual(
            resultados[0]['esperada'],
            {'conclusion': 'correcto', 'fechas': 'incorrecto'},
        )
        self.assertIsNone(resultados[1]['evaluacion'])


if __name__ == '__main__':
    unittest.main()
