import json
import tempfile
import unittest
from pathlib import Path

from ajuste_fino_informes_periciales.core import DimensionSpec
from ajuste_fino_informes_periciales.datos import CargadorInformes


class CargarInformesTest(unittest.TestCase):
    def test_carga_manifiesto_como_caso_de_evaluacion(self):
        with tempfile.TemporaryDirectory() as temporal:
            ruta_dataset = Path(temporal)
            ruta_informe = ruta_dataset / 'sinteticos' / 'informe.md'
            ruta_informe.parent.mkdir()
            ruta_informe.write_text('  Informe pericial.  \n', encoding='utf-8')
            ruta_manifest = ruta_dataset / 'entrenamiento.json'
            ruta_manifest.write_text(
                json.dumps([{
                    'path': 'sinteticos/informe.md',
                    'evaluacion_dimensiones': {'conclusion': 'correcto'},
                    'tipo': 'sintetico',
                }]),
                encoding='utf-8',
            )

            cargador = CargadorInformes(
                ruta_dataset,
                [DimensionSpec('conclusion', (
                    'correcto',
                    'incorrecto',
                    'no se puede determinar',
                ))],
            )
            casos = cargador.cargar(ruta_manifest)

            self.assertEqual(casos, [{
                'informe': 'informe.md',
                'path': 'sinteticos/informe.md',
                'tipo': 'sintetico',
                'markdown': 'Informe pericial.',
                'salida': {'conclusion': 'correcto'},
            }])
            self.assertEqual(cargador.resumen(casos), {
                'conclusion': {
                    'correcto': 1,
                    'incorrecto': 0,
                    'no se puede determinar': 0,
                },
            })

    def test_carga_y_resume_varias_dimensiones_sin_exigir_conclusion(self):
        with tempfile.TemporaryDirectory() as temporal:
            ruta_dataset = Path(temporal)
            ruta_informe = ruta_dataset / 'sinteticos' / 'informe.md'
            ruta_informe.parent.mkdir()
            ruta_informe.write_text('Informe pericial.', encoding='utf-8')
            ruta_manifest = ruta_dataset / 'entrenamiento.json'
            ruta_manifest.write_text(
                json.dumps([{
                    'path': 'sinteticos/informe.md',
                    'evaluacion_dimensiones': {
                        'fechas': 'incorrecto',
                        'indices': 'correcto',
                    },
                    'tipo': 'sintetico',
                }]),
                encoding='utf-8',
            )

            cargador = CargadorInformes(
                ruta_dataset,
                [
                    DimensionSpec('fechas', ('correcto', 'incorrecto')),
                    DimensionSpec('indices', ('correcto', 'incorrecto')),
                ],
            )

            casos = cargador.cargar(ruta_manifest)

            self.assertEqual(casos[0]['salida'], {
                'fechas': 'incorrecto',
                'indices': 'correcto',
            })
            self.assertEqual(cargador.resumen(casos), {
                'fechas': {'correcto': 0, 'incorrecto': 1},
                'indices': {'correcto': 1, 'incorrecto': 0},
            })

    def test_rechaza_dimensiones_desconocidas(self):
        with tempfile.TemporaryDirectory() as temporal:
            ruta_dataset = Path(temporal)
            ruta_informe = ruta_dataset / 'sinteticos' / 'informe.md'
            ruta_informe.parent.mkdir()
            ruta_informe.write_text('Informe pericial.', encoding='utf-8')
            ruta_manifest = ruta_dataset / 'entrenamiento.json'
            ruta_manifest.write_text(
                json.dumps([{
                    'path': 'sinteticos/informe.md',
                    'evaluacion_dimensiones': {
                        'fechas': 'correcto',
                        'tono': 'correcto',
                    },
                    'tipo': 'sintetico',
                }]),
                encoding='utf-8',
            )
            cargador = CargadorInformes(
                ruta_dataset,
                [
                    DimensionSpec('fechas', ('correcto', 'incorrecto')),
                    DimensionSpec('indices', ('correcto', 'incorrecto')),
                ],
            )

            with self.assertRaisesRegex(ValueError, 'dimensiones desconocidas'):
                cargador.cargar(ruta_manifest)

    def test_excluye_dimensiones_que_el_informe_no_configura(self):
        with tempfile.TemporaryDirectory() as temporal:
            ruta_dataset = Path(temporal)
            ruta_informe = ruta_dataset / 'sinteticos' / 'informe.md'
            ruta_informe.parent.mkdir()
            ruta_informe.write_text('Informe pericial.', encoding='utf-8')
            ruta_manifest = ruta_dataset / 'validacion.json'
            ruta_manifest.write_text(
                json.dumps([{
                    'path': 'sinteticos/informe.md',
                    'evaluacion_dimensiones': {'fechas': 'incorrecto'},
                    'tipo': 'sintetico',
                    'identificadores_variantes': {'fechas': 'fechas_01'},
                }]),
                encoding='utf-8',
            )
            cargador = CargadorInformes(
                ruta_dataset,
                [
                    DimensionSpec('fechas', ('correcto', 'incorrecto')),
                    DimensionSpec('indices', ('correcto', 'incorrecto')),
                ],
            )

            casos = cargador.cargar(ruta_manifest)

            self.assertEqual(casos[0]['salida'], {'fechas': 'incorrecto'})
            self.assertEqual(
                cargador.resumen(casos)['indices'], {'correcto': 0, 'incorrecto': 0}
            )

    def test_carga_evaluacion_sin_acceder_al_test(self):
        with tempfile.TemporaryDirectory() as temporal:
            ruta_dataset = Path(temporal)
            ruta_informe = ruta_dataset / 'sinteticos' / 'informe.md'
            ruta_informe.parent.mkdir()
            ruta_informe.write_text('Informe pericial.', encoding='utf-8')
            registro = {
                'path': 'sinteticos/informe.md',
                'evaluacion_dimensiones': {'conclusion': 'correcto'},
                'tipo': 'sintetico',
            }
            for nombre in ('entrenamiento.json', 'validacion.json'):
                (ruta_dataset / nombre).write_text(
                    json.dumps([registro]),
                    encoding='utf-8',
                )
            cargador = CargadorInformes(
                ruta_dataset,
                [DimensionSpec('conclusion', (
                    'correcto',
                    'incorrecto',
                    'no se puede determinar',
                ))],
            )

            entrenamiento, validacion = (
                cargador.cargar_entrenamiento_validacion()
            )

            self.assertEqual(len(entrenamiento), 1)
            self.assertEqual(len(validacion), 1)
            self.assertFalse((ruta_dataset / 'test.json').exists())


if __name__ == '__main__':
    unittest.main()
