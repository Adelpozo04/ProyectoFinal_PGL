
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ajuste_fino_informes_periciales.core import (
    ConfigValidator,
    DimensionHandler,
    DimensionSpec,
    SinteticGenerator,
)
from ajuste_fino_informes_periciales.datos.generador_manager import GeneradorManager
from ajuste_fino_informes_periciales.dimension_factory import DimensionFactory
from ajuste_fino_informes_periciales.dimensiones import (
    ConclusionConfigValidator,
    ConclusionSinteticGenerator,
    IndicesConfigValidator,
    IndicesSinteticGenerator,
)


class GeneradorPrueba(SinteticGenerator):
    def generar(self, contenido, configuracion, categoria):
        if categoria == configuracion['categoria_original']:
            return contenido
        return contenido.replace(
            f'{{{configuracion["id"]}}}',
            configuracion[categoria],
        )


class GeneradorOrdenPrueba(SinteticGenerator):
    def __init__(self, dimension_id):
        self.dimension_id = dimension_id

    def generar(self, contenido, configuracion, categoria):
        return f'{contenido}[{self.dimension_id}:{categoria}]'


class GeneradorManagerTest(unittest.TestCase):
    @staticmethod
    def _handler(dimension_id):
        return DimensionHandler(
            spec=DimensionSpec(
                id=dimension_id,
                valores_permitidos=('correcto', 'incorrecto'),
            ),
            config_validator=ConfigValidator(
                ('id', 'categoria_original', 'correcto', 'incorrecto')
            ),
            variant_generator=GeneradorPrueba(),
        )

    @staticmethod
    def _escribir_configuracion(ruta, nombre, dimensiones):
        (ruta / f'{nombre.removesuffix(".md")}.json').write_text(
            json.dumps({
                'archivo_original': nombre,
                'dimensiones': dimensiones,
            }),
            encoding='utf-8',
        )

    def test_producto_cartesiano_y_variantes_de_un_original_quedan_en_un_split(self):
        with tempfile.TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            configuraciones = raiz / 'configuraciones'
            originales = raiz / 'originales'
            dataset = raiz / 'dataset'
            configuraciones.mkdir()
            originales.mkdir()

            for nombre in ('a.md', 'b.md'):
                (originales / nombre).write_text(
                    '{conclusion}\n{fechas}\n',
                    encoding='utf-8',
                )
                self._escribir_configuracion(
                    configuraciones,
                    nombre,
                    {
                        'conclusion': {
                            'id': 'conclusion',
                            'categoria_original': 'correcto',
                            'correcto': 'correcta original',
                            'incorrecto': 'conclusion incorrecta',
                        },
                        'fechas': {
                            'id': 'fechas',
                            'categoria_original': 'correcto',
                            'correcto': 'fechas originales',
                            'incorrecto': 'fechas incorrectas',
                        },
                    },
                )

            manager = GeneradorManager([
                self._handler('conclusion'),
                self._handler('fechas'),
            ])
            manifiestos = manager.generar_variaciones_sinteticas(
                configuraciones,
                originales,
                dataset,
                train=1,
                validation=0,
                test=1,
            )

            self.assertEqual(len(manifiestos['entrenamiento']), 4)
            self.assertEqual(len(manifiestos['validacion']), 0)
            self.assertEqual(len(manifiestos['test']), 4)
            self.assertEqual(
                {
                    Path(registro['path']).name.split('__')[0]
                    for registro in manifiestos['entrenamiento']
                },
                {'a'},
            )
            self.assertEqual(
                {Path(registro['path']).name.split('__')[0] for registro in manifiestos['test']},
                {'b'},
            )
            for registros in manifiestos.values():
                for registro in registros:
                    self.assertEqual(
                        set(registro),
                        {'path', 'tipo', 'evaluacion_dimensiones'},
                    )
                    self.assertEqual(
                        set(registro['evaluacion_dimensiones']),
                        {'conclusion', 'fechas'},
                    )

    def test_dimensiones_se_ejecutan_por_prioridad_y_desempate_por_id(self):
        with tempfile.TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            configuraciones = raiz / 'configuraciones'
            originales = raiz / 'originales'
            dataset = raiz / 'dataset'
            configuraciones.mkdir()
            originales.mkdir()
            (originales / 'informe.md').write_text('inicio', encoding='utf-8')

            dimensiones = {}
            for dimension_id in ('zeta', 'beta', 'alfa'):
                dimensiones[dimension_id] = {
                    'id': dimension_id,
                    'categoria_original': 'correcto',
                    'correcto': '',
                    'incorrecto': '',
                }
            self._escribir_configuracion(
                configuraciones,
                'informe.md',
                dimensiones,
            )

            handlers = [
                DimensionHandler(
                    spec=DimensionSpec(
                        id=dimension_id,
                        valores_permitidos=('correcto', 'incorrecto'),
                        prioridad=prioridad,
                    ),
                    config_validator=ConfigValidator(
                        ('id', 'categoria_original', 'correcto', 'incorrecto')
                    ),
                    variant_generator=GeneradorOrdenPrueba(dimension_id),
                )
                for dimension_id, prioridad in (
                    ('zeta', 20),
                    ('beta', 10),
                    ('alfa', 10),
                )
            ]

            GeneradorManager(handlers).generar_variaciones_sinteticas(
                configuraciones,
                originales,
                dataset,
                train=1,
                validation=0,
                test=0,
            )

            contenidos = [
                ruta.read_text(encoding='utf-8')
                for ruta in (dataset / 'sinteticos').glob('*.md')
            ]
            combinacion_incorrecta = (
                'inicio[alfa:incorrecto][beta:incorrecto]'
                '[zeta:incorrecto]\n'
            )
            self.assertIn(combinacion_incorrecta, contenidos)
    """
    def test_uid_es_determinista_y_representa_todas_las_dimensiones(self):
        evaluacion = {'conclusion': 'correcto', 'fechas': 'incorrecto'}
        resumen = json.dumps(
            {'archivo_original': 'informe.md', 'dimensiones': evaluacion},
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        )
        esperado = hashlib.sha256(resumen.encode('utf-8')).hexdigest()[:16]

        self.assertEqual(
            GeneradorManager._uid('informe.md', evaluacion),
            esperado,
        )
    """
    def test_uid_es_determinista_y_representa_todas_las_dimensiones(self):
        evaluacion = {'conclusion': 'correcto', 'fechas': 'incorrecto'}
        identificadores = {'antecedentes': 'antecedentes_omision_01'}

        resumen = json.dumps(
            {
                'archivo_original': 'informe.md',
                'dimensiones': evaluacion,
                'identificadores_variantes': identificadores,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        )
        esperado = hashlib.sha256(resumen.encode('utf-8')).hexdigest()[:16]

        uid = GeneradorManager._uid(
            'informe.md',
            evaluacion,
            identificadores,
        )

        self.assertEqual(uid, esperado)

        # El mismo contenido debe producir siempre el mismo UID.
        self.assertEqual(
            uid,
            GeneradorManager._uid('informe.md', evaluacion, identificadores),
        )

        # Variantes distintas de una misma categoría deben tener UIDs diferentes.
        uid_otra_variante = GeneradorManager._uid(
            'informe.md',
            evaluacion,
            {'antecedentes': 'antecedentes_omision_02'},
        )
        self.assertNotEqual(uid, uid_otra_variante)

    def test_error_o_ignorando_dimension_desconocida_segundo_parametro(self):
        with tempfile.TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            configuraciones = raiz / 'configuraciones'
            originales = raiz / 'originales'
            configuraciones.mkdir()
            originales.mkdir()
            (originales / 'informe.md').write_text('Informe.', encoding='utf-8')
            self._escribir_configuracion(
                configuraciones,
                'informe.md',
                {'dimension_desconocida': {}},
            )
            manager = GeneradorManager([])

            with self.assertRaisesRegex(ValueError, 'no hay handler'):
                manager.generar_variaciones_sinteticas(
                    configuraciones,
                    originales,
                    raiz / 'dataset',
                    train=1,
                    validation=0,
                    test=0,
                )

            manifiestos = manager.generar_variaciones_sinteticas(
                configuraciones,
                originales,
                raiz / 'dataset',
                train=1,
                validation=0,
                test=0,
                ignorar_dimensiones_sin_handler=True,
            )
            self.assertEqual(len(manifiestos['entrenamiento']), 1)
            self.assertEqual(
                manifiestos['entrenamiento'][0]['evaluacion_dimensiones'],
                {},
            )

    def test_proporciones_fraccionarias_suman_uno_y_reparten_sin_perder_ficheros(self):
        cantidades = GeneradorManager._cantidades_por_split(
            5,
            train=0.7,
            validation=0.2,
            test=0.1,
        )

        self.assertEqual(cantidades, {
            'entrenamiento': 4,
            'validacion': 1,
            'test': 0,
        })

    def test_proporciones_permiten_generar_solo_entrenamiento_y_validacion(self):
        cantidades = GeneradorManager._cantidades_por_split(
            5,
            train=0.8,
            validation=0.2,
            test=0.0,
        )

        self.assertEqual(cantidades, {
            'entrenamiento': 4,
            'validacion': 1,
            'test': 0,
        })


class DimensionFactoryTest(unittest.TestCase):
    def test_crea_dimensiones_por_id_exacto_y_descubre_todas(self):
        factory = DimensionFactory()

        self.assertEqual(factory.CreateDimension('conclusion').spec.id, 'conclusion')
        self.assertEqual(factory.CreateDimension('indices').spec.id, 'indices')
        with self.assertRaisesRegex(ValueError, 'No existe un constructor'):
            factory.CreateDimension('conclusiones')

        """
        self.assertEqual(
            [handler.spec.id for handler in factory.CreateDimensions()],
            ['conclusion', 'indices'],
        )
        """

        self.assertEqual(
            [handler.spec.id for handler in factory.CreateDimensions()],
            [
                'antecedentes',
                'conclusion',
                'fechas',
                'indices',
                'registro_linguistico',
            ],
        )


class ConclusionComponentsTest(unittest.TestCase):
    def test_validator_usa_los_mismos_nombres_para_categoria_y_campo(self):
        validator = ConclusionConfigValidator()
        config = {
            'inicio': '## Conclusiones',
            'fin': None,
            'categoria_original': 'correcto',
            'correcto': '',
            'incorrecto': 'Conclusión incorrecta.',
            'no se puede determinar': 'Conclusión indeterminada.',
        }

        self.assertEqual(validator.validar(config), config)
        config_antigua = dict(config)
        config_antigua['incorrecta'] = config_antigua.pop('incorrecto')
        with self.assertRaisesRegex(ValueError, 'Campos no permitidos'):
            validator.validar(config_antigua)

    def test_generator_no_muta_la_cadena_original(self):
        original = (
            'Antecedentes.\n'
            '## Conclusiones\n'
            'Texto original.\n'
            '## Firma'
        )
        config = {
            'inicio': '## Conclusiones',
            'fin': '## Firma',
            'categoria_original': 'correcto',
            'incorrecto': '## Conclusiones\nTexto incorrecto.',
            'no se puede determinar': '## Conclusiones\nNo hay datos.',
            'original': '## Conclusiones\nTexto original.',
        }

        generado = ConclusionSinteticGenerator().generar(
            original,
            ConclusionConfigValidator().validar(config),
            'incorrecto',
        )

        self.assertIn('Texto incorrecto.', generado)
        self.assertNotIn('Texto incorrecto.', original)


class IndicesComponentsTest(unittest.TestCase):
    def setUp(self):
        self.original = (
            '# Informe\n\n'
            '## 1. Antecedentes\n'
            'Texto de antecedentes.\n'
            '### 1.1. Detalle\n\n'
            '## 2. Análisis\n'
            'Texto de análisis.\n'
            '### 2.1. Detalle\n'
        )
        self.config = {
            'categoria_original': 'correcto',
            'correcto': [],
            'incorrecto': [
                '## 2. Análisis',
                '## 1. Antecedentes',
            ],
            'original': [
                '## 1. Antecedentes',
                '## 2. Análisis',
            ],
        }

    def test_generator_reordena_bloques_completos_y_conserva_numeracion(self):
        self.config['incorrecto'] = [
            '## 2. Análisis',
            '## 1. Antecedentes',
        ]
        generado = IndicesSinteticGenerator().generar(
            self.original,
            IndicesConfigValidator().validar(self.config),
            'incorrecto',
        )

        self.assertIn('## 1. Análisis\nTexto de análisis.', generado)
        self.assertIn('## 2. Antecedentes\nTexto de antecedentes.', generado)
        self.assertIn('### 1.1. Detalle', generado)
        self.assertIn('### 2.1. Detalle', generado)
        self.assertIn('Texto de antecedentes.', self.original)
        self.assertIn('Texto de análisis.', self.original)

    def test_validator_rechaza_una_variante_con_distinta_longitud(self):
        config = dict(self.config)
        config['incorrecto'] = ['## 2. Conclusiones']

        with self.assertRaisesRegex(ValueError, '2 encabezados'):
            IndicesConfigValidator().validar(config)

    def test_generator_rechaza_originales_desordenados(self):
        config = dict(self.config)
        config['original'] = [
            '## 2. Análisis',
            '## 1. Antecedentes',
        ]

        with self.assertRaisesRegex(ValueError, 'orden configurado'):
            IndicesSinteticGenerator().generar(
                self.original,
                IndicesConfigValidator().validar(config),
                'incorrecto',
            )

    def test_validator_admite_encabezados_textuales_extraidos_de_pdf(self):
        config = {
            'categoria_original': 'correcto',
            'correcto': [],
            'incorrecto': [
                '2.- ANÁLISIS',
                '1.- INTRODUCCIÓN',
            ],
            'original': [
                '1.- INTRODUCCIÓN',
                '2.- ANÁLISIS',
            ],
        }

        validada = IndicesConfigValidator().validar(config)

        self.assertEqual(validada['original'], config['original'])

    def test_actualiza_referencias_y_reordena_el_indice(self):
        original = (
            '## ÍNDICE\n'
            '1.- Introducción       2\n'
            '2.- Análisis           3\n\n'
            '## 1.- INTRODUCCIÓN\n'
            'Consúltese 2.- ANÁLISIS.\n\n'
            '## 2.- ANÁLISIS\n'
            'Contenido del análisis.\n'
        )
        config = {
            'categoria_original': 'correcto',
            'correcto': [],
            'incorrecto': [
                '## ÍNDICE',
                '## 2.- ANÁLISIS',
                '## 1.- INTRODUCCIÓN',
            ],
            'original': [
                '## ÍNDICE',
                '## 1.- INTRODUCCIÓN',
                '## 2.- ANÁLISIS',
            ],
        }

        generado = IndicesSinteticGenerator().generar(
            original,
            IndicesConfigValidator().validar(config),
            'incorrecto',
        )

        indice_analisis = generado.index('1.- ANÁLISIS')
        indice_introduccion = generado.index('2.- INTRODUCCIÓN')
        self.assertLess(indice_analisis, indice_introduccion)
        self.assertIn('1.- ANÁLISIS           3', generado)
        self.assertIn('2.- INTRODUCCIÓN       2', generado)
        self.assertIn('Consúltese 1.- ANÁLISIS.', generado)

    def test_renumera_encabezados_internos_sin_espacio_tras_separador(self):
        original = (
            '## 1. Identificación\n'
            '1.-IDENTIFICACION:\n'
            'Contenido.\n\n'
            '## 2.-SOLICITANTE.\n'
            'Solicitante.\n'
        )
        config = {
            'categoria_original': 'correcto',
            'correcto': [],
            'incorrecto': [
                '## 2.-SOLICITANTE.',
                '## 1. Identificación',
            ],
            'original': [
                '## 1. Identificación',
                '## 2.-SOLICITANTE.',
            ],
        }

        generado = IndicesSinteticGenerator().generar(
            original,
            IndicesConfigValidator().validar(config),
            'incorrecto',
        )

        self.assertIn('## 1. SOLICITANTE.', generado)
        self.assertIn('## 2.-Identificación', generado)
        self.assertIn('2.-IDENTIFICACION:', generado)

    def test_genera_dos_intercambios_independientes(self):
        original = (
            '## 1. A\n'
            'Contenido A. Véase 2. B y 3. C.\n\n'
            '## 2. B\n'
            'Contenido B.\n\n'
            '## 3. C\n'
            'Contenido C.\n\n'
            '## 4. D\n'
            'Contenido D.\n'
        )
        config = {
            'categoria_original': 'correcto',
            'correcto': [],
            'incorrecto': [
                '## 2. B',
                '## 1. A',
                '## 4. D',
                '## 3. C',
            ],
            'original': [
                '## 1. A',
                '## 2. B',
                '## 3. C',
                '## 4. D',
            ],
        }

        generado = IndicesSinteticGenerator().generar(
            original,
            IndicesConfigValidator().validar(config),
            'incorrecto',
        )

        self.assertLess(generado.index('## 1. B'), generado.index('## 2. A'))
        self.assertLess(generado.index('## 3. D'), generado.index('## 4. C'))
        self.assertIn('Véase 1. B y 4. C.', generado)


if __name__ == '__main__':
    unittest.main()
