import contextlib
import io
import json
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from ajuste_fino_informes_periciales import train
from ajuste_fino_informes_periciales.config.input_config import (
    ExecutionsConfig,
    GenerationConfig,
    InputConfig,
    ModelConfig,
    OutputConfig,
    TrainingConfig,
    cargar_input_config,
    cargar_input_config_con_fallback,
)
from ajuste_fino_informes_periciales.config.settings import settings
from ajuste_fino_informes_periciales.dimension_factory import DimensionFactory
from ajuste_fino_informes_periciales.evaluador_modelo import EvaluadorModelo
from ajuste_fino_informes_periciales.utils.limite_tokens_error import LimiteTokensError
from ajuste_fino_informes_periciales.utils.prompt_manager import PromptManager

class InferenciaTest(unittest.TestCase):
    @staticmethod
    def _configuracion_base(**cambios):
        model_campos = {
            'model_name': 'Qwen/Qwen2.5-0.5B-Instruct',
            'prompt_tokens_desired': 20000,
            'prompt_tokens_min': 8000,
            'output_tokens': 200,
            'model_temperature': 0.0,
            'fail_on_token_limit': False,
        }
        training_campos = {
            'epochs': 1,
            'learning_rate': 0.0001,
            'lora_rank': 8,
            'lora_alpha': 16,
            'lora_dropout': 0.0,
            'offload_activations': True,
        }
        executions_campos = {
            'evaluate_base': True,
            'train_lora': True,
            'evaluate_lora': True,
            'max_validation_data': None,
        }
        generation_campos = {
            'regenerate_synthetic_data': False,
            'train_ratio': 0.7,
            'validation_ratio': 0.15,
            'test_ratio': 0.15,
        }
        output_campos = {
            'show_confusion_matrices': False,
            'generate_html_report': False,
        }
        valores = {
            'experiment_name': 'test_exp',
        }
        for clave, valor in cambios.items():
            if clave in model_campos:
                model_campos[clave] = valor
            elif clave in training_campos:
                training_campos[clave] = valor
            elif clave in executions_campos:
                executions_campos[clave] = valor
            elif clave in generation_campos:
                generation_campos[clave] = valor
            elif clave in output_campos:
                output_campos[clave] = valor
            else:
                valores[clave] = valor
        return InputConfig(
            model=ModelConfig(**model_campos),
            training=TrainingConfig(**training_campos),
            executions=ExecutionsConfig(**executions_campos),
            generation=GenerationConfig(**generation_campos),
            output=OutputConfig(**output_campos),
            **valores,
        )

    def test_config_json_predeterminado_es_valido(self):
        config = cargar_input_config(json_path=settings.default_config_file)
        self.assertEqual(config.experiment_name, 'default')
        self.assertEqual(config.description, '')
        self.assertIsNone(config.dimensions)
        self.assertEqual(config.model.model_name, 'Qwen/Qwen2.5-0.5B-Instruct')
        self.assertEqual(config.model.prompt_tokens_desired, 20000)
        self.assertEqual(config.model.prompt_tokens_min, 8000)
        self.assertEqual(config.training.epochs, 10)
        self.assertTrue(config.training.offload_activations)
        self.assertTrue(config.executions.evaluate_base)
        self.assertIsNone(config.executions.max_validation_data)
        self.assertTrue(config.generation.regenerate_synthetic_data)
        self.assertEqual(config.generation.train_ratio, 0.8)
        self.assertEqual(config.generation.combinations.mixing, 'groups')
        self.assertTrue(config.output.generate_html_report)

    def test_dimensions_valida_y_filtra_factory_y_combinaciones(self):
        self.assertEqual(
            self._configuracion_base(dimensions=['fechas']).dimensions,
            ['fechas'],
        )
        with self.assertRaises(ValueError):
            self._configuracion_base(dimensions=[])
        with self.assertRaises(ValueError):
            self._configuracion_base(dimensions=['fechas', 'fechas'])

        config = self._configuracion_base(
            dimensions=['fechas'],
            evaluate_base=False,
            train_lora=False,
            evaluate_lora=False,
        )
        cargado = SimpleNamespace(
            modelo=object(),
            tokenizador=object(),
            modo_memoria='ram',
            dispositivo='cpu',
            max_tokens_prompt=1024,
        )
        with (
            mock.patch.object(
                train, 'preparar_datos', return_value=([], [])
            ) as preparar,
            mock.patch.object(train, 'PromptManager'),
            mock.patch.object(train, 'GestorModelo') as gestor,
            mock.patch.object(train, 'PromptTokensStats'),
            mock.patch.object(train, '_finalizar_evaluacion'),
        ):
            gestor.return_value.cargar.return_value = cargado
            train.entrenar(config)

        dimensiones_pasadas = preparar.call_args.args[1]
        self.assertEqual([d.spec.id for d in dimensiones_pasadas], ['fechas'])

    def test_max_validation_data_ignora_none_y_menos_uno_y_limita_ejecucion(self):
        self.assertIsNone(self._configuracion_base(max_validation_data=None).executions.limite_validacion)
        self.assertIsNone(self._configuracion_base(max_validation_data=-1).executions.limite_validacion)
        self.assertEqual(self._configuracion_base(max_validation_data=3).executions.limite_validacion, 3)
        with self.assertRaises(ValueError):
            self._configuracion_base(max_validation_data=0)
        with self.assertRaises(ValueError):
            self._configuracion_base(max_validation_data=-2)

        validacion = [{'id': 'v1'}, {'id': 'v2'}, {'id': 'v3'}]
        cargado = SimpleNamespace(
            modelo=object(),
            tokenizador=object(),
            modo_memoria='ram',
            dispositivo='cpu',
            max_tokens_prompt=1024,
        )
        for valor_config, esperado in ((2, validacion[:2]), (-1, validacion), (None, validacion)):
            config = self._configuracion_base(
                evaluate_base=True,
                train_lora=False,
                evaluate_lora=False,
                max_validation_data=valor_config,
            )
            with (
                mock.patch.object(train, 'preparar_datos', return_value=([], validacion)),
                mock.patch.object(train, 'PromptManager'),
                mock.patch.object(train, 'GestorModelo') as gestor,
                mock.patch.object(train, 'PromptTokensStats'),
                mock.patch.object(train, 'evaluar', return_value=[]) as evaluar,
                mock.patch.object(train, 'ComparadorResultados'),
                mock.patch.object(train, 'InformeHtml'),
            ):
                gestor.return_value.cargar.return_value = cargado
                train.entrenar(config)
            self.assertEqual(evaluar.call_args.args[4], esperado)

    def test_directrices_no_imitan_la_estructura_json_de_salida(self):
        manager = PromptManager(DimensionFactory().CreateDimensions())

        mensajes = manager.mensajes('Informe de prueba.')
        sistema = mensajes[0]['content']

        self.assertNotIn('"conclusion": {', sistema)
        self.assertNotIn('"indices": {', sistema)
        self.assertIn('Dimensión conclusion\nObjetivo:', sistema)
        self.assertIn('Dimensión indices\nObjetivo:', sistema)
        self.assertNotIn('- - Dimensión', sistema)

    def test_para_limita_prompt_y_contrato_a_las_dimensiones_del_informe(self):
        manager = PromptManager(DimensionFactory().CreateDimensions())

        parcial = manager.para({'indices': 'correcto', 'conclusion': 'correcto'})

        texto = '\n'.join(m['content'] for m in parcial.mensajes('Informe.'))
        self.assertIn('Dimensión indices', texto)
        self.assertNotIn('Dimensión antecedentes', texto)
        self.assertNotIn('fechas:', texto)
        respuesta = {'conclusion': 'correcto', 'indices': 'incorrecto'}
        self.assertEqual(
            parcial.formato_salida.validar_salida(json.dumps(respuesta)), respuesta
        )
        with self.assertRaises(ValueError):
            manager.formato_salida.validar_salida(json.dumps(respuesta))
        for invalidas in ([], ['tono']):
            with self.assertRaises(ValueError):
                manager.para(invalidas)

    def test_configuracion_admite_generar_sin_test(self):
        config = self._configuracion_base(
            train_ratio=0.8,
            validation_ratio=0.2,
            test_ratio=0.0,
        )

        self.assertEqual(config.generation.test_ratio, 0.0)

    def test_configuracion_rechaza_ratios_que_no_suman_uno(self):
        with self.assertRaisesRegex(ValueError, 'deben sumar 1'):
            self._configuracion_base(
                train_ratio=0.7,
                validation_ratio=0.2,
                test_ratio=0.2,
            )

    def test_solo_inferencia_evalua_base_sin_entrenar(self):
        config = self._configuracion_base(
            evaluate_base=False,
            train_lora=True,
            evaluate_lora=True,
            regenerate_synthetic_data=False,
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
            mock.patch.object(train, 'InformeHtml'),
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
            combinaciones=mock.ANY,
        )
        evaluar.assert_called_once()
        self.assertTrue(evaluar.call_args.kwargs['prompt_engineering'])
        self.assertIs(evaluar.call_args.args[4], casos_validacion)
        self.assertFalse(evaluar.call_args.kwargs['configuracion'].executions.train_lora)
        comparador.return_value.mostrar.assert_called_once()

    def test_limita_casos_de_validacion_para_la_evaluacion(self):
        config = self._configuracion_base(
            evaluate_base=True,
            train_lora=False,
            evaluate_lora=False,
            regenerate_synthetic_data=False,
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
            mock.patch.object(train, 'InformeHtml'),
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
            mock.patch.object(train, 'InformeHtml'),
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
            combinaciones=mock.ANY,
        )
        gestor.return_value.cargar_adaptador.assert_called_once_with(
            cargado.modelo,
            ruta_adaptador=settings.adapter_dir / config.identificador_salida,
        )
        evaluar.assert_called_once()
        self.assertIs(evaluar.call_args.args[0], modelo_lora)
        self.assertFalse(evaluar.call_args.kwargs['prompt_engineering'])
        self.assertFalse(evaluar.call_args.kwargs['configuracion'].executions.evaluate_base)
        self.assertFalse(evaluar.call_args.kwargs['configuracion'].executions.train_lora)
        self.assertTrue(evaluar.call_args.kwargs['configuracion'].executions.evaluate_lora)

    def test_finalizar_evaluacion_genera_informe_cuando_esta_activado(self):
        config = self._configuracion_base(generate_html_report=True)
        dimensiones = [SimpleNamespace(
            spec=SimpleNamespace(id='conclusion', valores_permitidos=('correcto',)),
        )]
        comparacion_base = {
            'nombre_completo': 'Modelo base',
            'abreviatura': 'BASE',
            'resultados': [{
                'id': 'informe.md',
                'esperada': {'conclusion': 'correcto'},
                'texto': '{"conclusion":"correcto"}',
                'evaluacion': {'conclusion': 'correcto'},
                'error': None,
            }],
        }
        comparacion_lora = {
            'nombre_completo': 'Modelo LoRA',
            'abreviatura': 'LORA',
            'resultados': [{
                'id': 'informe.md',
                'esperada': {'conclusion': 'correcto'},
                'texto': '{"conclusion":"correcto"}',
                'evaluacion': {'conclusion': 'correcto'},
                'error': None,
            }],
        }
        comparaciones = [comparacion_base, comparacion_lora]

        with (
            mock.patch.object(train, 'ComparadorResultados'),
            mock.patch.object(train, 'InformeHtml') as informe,
            mock.patch.object(
                train,
                'settings',
                SimpleNamespace(
                    results_output_dir=mock.Mock(
                        __truediv__=mock.Mock(side_effect=lambda nombre: f'resultados/{nombre}'),
                    ),
                    report_output_dir=mock.Mock(
                        __truediv__=mock.Mock(side_effect=lambda nombre: f'informes/{nombre}'),
                    ),
                    report_template_file='comparativa.html',
                    inference_report_template_file='individual.html',
                ),
            ),
        ):
            informe.return_value.guardar_resultados.side_effect = lambda ruta, metadatos=None: ruta
            informe.return_value.generar_solo_html.side_effect = lambda ruta: ruta
            train._finalizar_evaluacion(config, comparaciones, dimensiones)

        self.assertEqual(informe.call_count, 3)
        informe.assert_any_call([comparacion_base], [dimensiones[0].spec])
        informe.assert_any_call([comparacion_lora], [dimensiones[0].spec])
        informe.assert_any_call(
            comparaciones,
            [dimensiones[0].spec],
            ruta_plantilla='comparativa.html',
            comparativo=True,
        )
        sufijo = config.identificador_salida
        metadatos_esperados = {
            'experiment_name': 'test_exp',
            'experiment_id': sufijo,
            'config_hash': config.config_hash,
            'description': '',
            'model_name': 'Qwen/Qwen2.5-0.5B-Instruct',
            'config': config.model_dump(mode='json'),
        }
        informe.return_value.guardar_resultados.assert_any_call(
            f'resultados/resultados-base-{sufijo}.json',
            metadatos=metadatos_esperados,
        )
        informe.return_value.guardar_resultados.assert_any_call(
            f'resultados/resultados-lora-{sufijo}.json',
            metadatos=metadatos_esperados,
        )
        informe.return_value.generar_solo_html.assert_called_once_with(
            f'informes/informe-comparacion-{sufijo}.html',
        )

    def test_limite_de_tokens_falla_antes_de_evaluar_y_entrenar(self):
        entrenamiento = [{'id': 'entrenamiento'}]
        validacion = [{'id': 'validacion'}]
        conteos = {
            'entrenamiento': [
                {'nombre': 'largo__a1.md', 'total_tokens': 1500},
                {'nombre': 'largo__b2.md', 'total_tokens': 1200},
                {'nombre': 'justo__c3.md', 'total_tokens': 1024},
            ],
            'validacion': [{'nombre': 'otro__d4.md', 'total_tokens': 1025}],
        }

        def ejecutar(**cambios):
            with (
                mock.patch.object(
                    train, 'preparar_datos', return_value=(entrenamiento, validacion)
                ),
                mock.patch.object(train, 'PromptManager'),
                mock.patch.object(train, 'GestorModelo') as gestor,
                mock.patch.object(train, 'PromptTokensStats') as estadisticas,
                mock.patch.object(train, 'evaluar', return_value=[]) as evaluar,
                mock.patch.object(train, '_finalizar_evaluacion'),
                mock.patch.object(train, 'EntrenadorLoRA') as entrenador,
            ):
                gestor.return_value.cargar.return_value.max_tokens_prompt = 1024
                entrenador.return_value.modelo.parameters.return_value = []
                estadisticas.return_value.contar.side_effect = (
                    lambda casos: conteos[casos[0]['id']]
                )
                error = None
                try:
                    train.entrenar(self._configuracion_base(**cambios))
                except LimiteTokensError as capturado:
                    error = capturado
                return error, evaluar, entrenador

        error, evaluar, entrenador = ejecutar(fail_on_token_limit=True)
        self.assertEqual(error.excedidos, {'largo': [1500, 1200], 'otro': [1025]})
        self.assertIn('largo: hasta 1500 tokens (2 variantes)', str(error))
        evaluar.assert_not_called()
        entrenador.assert_not_called()

        error, _, _ = ejecutar(fail_on_token_limit=True, train_lora=False)
        self.assertEqual(error.excedidos, {'otro': [1025]})

        error, _, entrenador = ejecutar()
        self.assertIsNone(error)
        self.assertTrue(entrenador.call_args.kwargs['recortar_informes'])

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
        constructor.para = mock.Mock(return_value=constructor)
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
        constructor.para.assert_called_with(casos[1]['salida'])

    def test_experiment_name_valida_nombres_windows(self):
        self.assertEqual(
            self._configuracion_base(experiment_name='train_all_fechas').experiment_name,
            'train_all_fechas',
        )
        invalidos = [
            '   ',
            'exp:1',
            'exp/1',
            'exp\\1',
            'exp*1',
            'exp?1',
            'exp"1',
            'exp<1>',
            'exp|1',
            'exp.',
            ' exp',
            'exp ',
            '.',
            '..',
            'CON',
            'nul',
            'COM1',
            'LPT9.json',
            'exp\n1',
        ]
        for nombre in invalidos:
            with self.subTest(nombre=nombre):
                with self.assertRaises(ValueError):
                    self._configuracion_base(experiment_name=nombre)

    def test_identificador_salida_usa_experiment_name_y_hash_config(self):
        config_a = self._configuracion_base(
            experiment_name='train_all_fechas',
            model_name='Qwen/Qwen2.5-0.5B-Instruct',
            generate_html_report=True,
        )
        config_a_copia = self._configuracion_base(
            experiment_name='train_all_fechas',
            description='Otra descripcion distinta',
            evaluate_base=False,
            train_lora=False,
            evaluate_lora=True,
            regenerate_synthetic_data=True,
            model_name='Qwen/Qwen2.5-0.5B-Instruct',
            generate_html_report=False,
            show_confusion_matrices=True,
        )
        config_b = self._configuracion_base(
            experiment_name='train_all_fechas',
            model_name='Qwen/Qwen2.5-1.5B-Instruct',
            generate_html_report=True,
        )

        self.assertEqual(len(config_a.config_hash), 8)
        self.assertEqual(config_a.config_hash, config_a_copia.config_hash)
        self.assertNotEqual(config_a.config_hash, config_b.config_hash)
        self.assertEqual(
            config_a.identificador_salida,
            f'train_all_fechas-{config_a.config_hash}',
        )

        dimensiones = [SimpleNamespace(
            spec=SimpleNamespace(id='fechas', valores_permitidos=('correcto',)),
        )]
        comparaciones = [{
            'nombre_completo': 'Modelo base',
            'abreviatura': 'BASE',
            'resultados': [{
                'id': 'informe.md',
                'esperada': {'fechas': 'correcto'},
                'texto': '{"fechas":"correcto"}',
                'evaluacion': {'fechas': 'correcto'},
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
                    results_output_dir=mock.Mock(
                        __truediv__=mock.Mock(side_effect=lambda nombre: f'resultados/{nombre}'),
                    ),
                    report_output_dir=mock.Mock(
                        __truediv__=mock.Mock(side_effect=lambda nombre: f'informes/{nombre}'),
                    ),
                    report_template_file='comparativa.html',
                    inference_report_template_file='individual.html',
                ),
            ),
        ):
            informe.return_value.guardar_resultados.side_effect = lambda r, metadatos=None: r
            informe.return_value.generar_solo_html.side_effect = lambda r: r
            train._finalizar_evaluacion(config_a, comparaciones, dimensiones)

        sufijo = config_a.identificador_salida
        informe.return_value.guardar_resultados.assert_called_once_with(
            f'resultados/resultados-base-{sufijo}.json',
            metadatos={
                'experiment_name': 'train_all_fechas',
                'experiment_id': sufijo,
                'config_hash': config_a.config_hash,
                'description': '',
                'model_name': 'Qwen/Qwen2.5-0.5B-Instruct',
                'config': config_a.model_dump(mode='json'),
            },
        )
        informe.return_value.generar_solo_html.assert_called_once_with(
            f'informes/informe-inferencia-{sufijo}.html',
        )

    def test_fallback_config_incompleta_registra_warning(self):
        with mock.patch(
            'ajuste_fino_informes_periciales.config.input_config.logger.warning'
        ) as warning_mock:
            config = cargar_input_config_con_fallback(
                json_value='{"experiment_name": "incompleto"}',
                json_path=None,
                ruta_predeterminada=settings.default_config_file,
            )

        self.assertEqual(config.experiment_name, 'default')
        warning_mock.assert_called_once()
        self.assertIn('fallback', warning_mock.call_args.args[0].lower())
        self.assertTrue(warning_mock.call_args.kwargs['campos_faltantes'])


if __name__ == '__main__':
    unittest.main()
