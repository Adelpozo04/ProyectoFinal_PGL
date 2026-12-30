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
from ajuste_fino_informes_periciales.dimension_factory import DimensionFactory
from ajuste_fino_informes_periciales.utils.prompt_manager import PromptManager

class InferenciaTest(unittest.TestCase):
    @staticmethod
    def _configuracion_base(**cambios):
        valores = {
            'epochs': 1,
            'learning_rate': 0.0001,
            'output_tokens': 200,
            'model_temperature': 0.0,
            'lora_rank': 8,
            'lora_alpha': 16,
            'lora_dropout': 0.0,
            'offload_activations': True,
            'evaluate_base': True,
            'train_lora': True,
            'evaluate_lora': True,
            'regenerate_synthetic_data': False,
            'show_confusion_matrices': False,
        }
        valores.update(cambios)
        return InputConfig(**valores)

    def test_directrices_no_imitan_la_estructura_json_de_salida(self):
        manager = PromptManager(DimensionFactory().CreateDimensions())

        mensajes = manager.mensajes('Informe de prueba.')
        sistema = mensajes[0]['content']

        self.assertNotIn('"conclusion": {', sistema)
        self.assertNotIn('"indices": {', sistema)
        self.assertIn('Dimensión conclusion\nObjetivo:', sistema)
        self.assertIn('Dimensión indices\nObjetivo:', sistema)
        self.assertNotIn('- - Dimensión', sistema)

    def test_configuracion_admite_generar_sin_test(self):
        config = self._configuracion_base(
            train_ratio=0.8,
            validation_ratio=0.2,
            test_ratio=0.0,
        )

        self.assertEqual(config.test_ratio, 0.0)

    def test_configuracion_rechaza_ratios_que_no_suman_uno(self):
        with self.assertRaisesRegex(ValueError, 'deben sumar 1'):
            self._configuracion_base(
                train_ratio=0.7,
                validation_ratio=0.2,
                test_ratio=0.2,
            )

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
            ) as preparar,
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
        preparar.assert_called_once_with(
            False,
            mock.ANY,
            mock.ANY,
            mock.ANY,
            mock.ANY,
            completar_dimensiones_correctas=True,
        )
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
            ) as preparar,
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

    def test_solo_inferencia_lora_carga_adaptador_sin_entrenar(self):
        config = self._configuracion_base()
        cargado = SimpleNamespace(
            modelo=object(),
            tokenizador=object(),
            modo_memoria='ram',
            dispositivo='cpu',
            max_tokens_prompt=1024,
        )
        modelo_lora = object()
        validacion = [{'id': 'validacion'}]
        with (
            mock.patch.object(
                sys,
                'argv',
                ['train-lora', '--solo-inferencia-lora'],
            ),
            mock.patch.object(
                train,
                'cargar_input_config_con_fallback',
                return_value=config,
            ),
            mock.patch.object(
                train,
                'preparar_datos',
                return_value=([], validacion),
            ) as preparar,
            mock.patch.object(train, 'PromptManager'),
            mock.patch.object(train, 'GestorModelo') as gestor,
            mock.patch.object(train, 'PromptTokensStats'),
            mock.patch.object(train, 'evaluar', return_value=[]) as evaluar,
            mock.patch.object(train, 'ComparadorResultados'),
            mock.patch.object(train, 'EntrenadorLoRA') as entrenador,
        ):
            gestor.return_value.cargar.return_value = cargado
            gestor.return_value.cargar_adaptador.return_value = modelo_lora
            train.main()

        entrenador.assert_not_called()
        preparar.assert_called_once_with(
            False,
            mock.ANY,
            mock.ANY,
            mock.ANY,
            mock.ANY,
            completar_dimensiones_correctas=True,
        )
        gestor.return_value.cargar_adaptador.assert_called_once_with(cargado.modelo)
        evaluar.assert_called_once()
        self.assertIs(evaluar.call_args.args[0], modelo_lora)
        self.assertFalse(evaluar.call_args.kwargs['prompt_engineering'])
        self.assertFalse(evaluar.call_args.kwargs['configuracion'].evaluate_base)
        self.assertFalse(evaluar.call_args.kwargs['configuracion'].train_lora)
        self.assertTrue(evaluar.call_args.kwargs['configuracion'].evaluate_lora)

    def test_finalizar_evaluacion_genera_informe_cuando_esta_activado(self):
        config = self._configuracion_base(generate_html_report=True)
        dimensiones = [SimpleNamespace(
            spec=SimpleNamespace(id='conclusion', valores_permitidos=('correcto',)),
        )]
        comparaciones = [{
            'nombre_completo': 'Modelo base',
            'abreviatura': 'BASE',
            'resultados': [{
                'id': 'informe.md',
                'esperada': {'conclusion': 'correcto'},
                'texto': '{"conclusion":"correcto"}',
                'evaluacion': {'conclusion': 'correcto'},
                'error': None,
            }],
        }]

        with (
            mock.patch.object(train, 'ComparadorResultados'),
            mock.patch.object(train, 'InformeHtml') as informe,
            mock.patch.object(
                train,
                'settings',
                SimpleNamespace(
                    report_output_dir=mock.Mock(
                        __truediv__=mock.Mock(return_value='salida.html'),
                    ),
                    report_template_file='comparativa.html',
                    inference_report_template_file='individual.html',
                ),
            ),
        ):
            informe.return_value.generar.return_value = ('salida.json', 'salida.html')
            train._finalizar_evaluacion(config, comparaciones, dimensiones)

        informe.assert_called_once()
        informe.assert_called_once_with(
            comparaciones,
            [dimensiones[0].spec],
            ruta_plantilla='comparativa.html',
            comparativo=True,
        )
        informe.return_value.generar.assert_called_once_with(
            'salida.html',
            'salida.html',
        )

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
