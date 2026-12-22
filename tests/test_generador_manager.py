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
)


class GeneradorPrueba(SinteticGenerator):
    def generar(self, contenido, configuracion, categoria):
        if categoria == configuracion['categoria_original']:
            return contenido
        return contenido.replace(
            f'{{{configuracion["id"]}}}',
            configuracion[categoria],
        )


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


class DimensionFactoryTest(unittest.TestCase):
    def test_crea_conclusion_por_id_exacto_y_descubre_todas(self):
        factory = DimensionFactory()

        self.assertEqual(factory.CreateDimension('conclusion').spec.id, 'conclusion')
        with self.assertRaisesRegex(ValueError, 'No existe un constructor'):
            factory.CreateDimension('conclusiones')
        self.assertEqual(
            [handler.spec.id for handler in factory.CreateDimensions()],
            ['conclusion'],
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


if __name__ == '__main__':
    unittest.main()
