
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ajuste_fino_informes_periciales.datos.generador_manager import (
    GeneradorManager,
)
from ajuste_fino_informes_periciales.dimension_factory import DimensionFactory


class RegistroLinguisticoIntegracionTest(unittest.TestCase):

    def test_integracion_conclusion_y_registro_linguistico(self):
        raiz = Path(__file__).resolve().parents[1]

        ruta_configuracion_original = (
            raiz
            / 'configuraciones_variaciones_sinteticas'
            / 'Ejemplo-Informe-Dictamen-2.json'
        )

        ruta_informe_original = (
            raiz
            / 'datos'
            / 'informes'
            / 'originales'
            / 'Ejemplo-Informe-Dictamen-2.md'
        )

        datos = json.loads(
            ruta_configuracion_original.read_text(encoding='utf-8')
        )

        with tempfile.TemporaryDirectory() as temporal:
            temporal = Path(temporal)

            configuraciones = temporal / 'configuraciones'
            originales = temporal / 'originales'
            dataset = temporal / 'dataset'

            configuraciones.mkdir()
            originales.mkdir()

            nombre = 'Ejemplo-Informe-Dictamen-2.md'

            # Copiamos únicamente las dos dimensiones que queremos probar.
            configuracion_temporal = {
                'archivo_original': nombre,
                'dimensiones': {
                    'conclusion': datos['dimensiones']['conclusion'],
                    'registro_linguistico': (
                        datos['dimensiones']['registro_linguistico']
                    ),
                },
            }

            (configuraciones / 'Ejemplo-Informe-Dictamen-2.json').write_text(
                json.dumps(configuracion_temporal, ensure_ascii=False),
                encoding='utf-8',
            )

            contenido_original = ruta_informe_original.read_text(
                encoding='utf-8'
            )

            (originales / nombre).write_text(
                contenido_original,
                encoding='utf-8',
            )

            # Utilizamos los handlers reales de la factoría.
            factory = DimensionFactory()

            manager = GeneradorManager([
                factory.CreateDimension('conclusion'),
                factory.CreateDimension('registro_linguistico'),
            ])

            manifiestos = manager.generar_variaciones_sinteticas(
                configuraciones,
                originales,
                dataset,
                train=1,
                validation=0,
                test=0,
            )

            registros = manifiestos['entrenamiento']

            self.assertEqual(len(registros), 27)
            self.assertEqual(len(manifiestos['validacion']), 0)
            self.assertEqual(len(manifiestos['test']), 0)

            # Comprobamos las categorías generadas.
            categorias_conclusion = {
                registro['evaluacion_dimensiones']['conclusion']
                for registro in registros
            }

            self.assertEqual(
                categorias_conclusion,
                {'correcto', 'incorrecto', 'no se puede determinar'},
            )

            categorias_registro = {
                registro['evaluacion_dimensiones']['registro_linguistico']
                for registro in registros
            }

            self.assertEqual(
                categorias_registro,
                {'correcto', 'incorrecto'},
            )

            # Cada una de las ocho variantes debe aparecer
            # combinada con las tres categorías de conclusión.
            variantes = (
                datos['dimensiones']['registro_linguistico']['variantes']
            )

            identificadores = Counter(
                registro.get('identificadores_variantes', {}).get(
                    'registro_linguistico'
                )
                for registro in registros
                if 'registro_linguistico'
                in registro.get('identificadores_variantes', {})
            )

            self.assertEqual(len(variantes), 8)

            for variante in variantes:
                self.assertEqual(
                    identificadores[variante['id']],
                    3,
                    msg=f'Variante incorrectamente combinada: {variante["id"]}',
                )

            # Solo debe existir una combinación completamente original.
            originales_generados = [
                registro
                for registro in registros
                if registro['tipo'] == 'original'
            ]

            self.assertEqual(len(originales_generados), 1)

            self.assertEqual(
                originales_generados[0]['evaluacion_dimensiones'],
                {
                    'conclusion': 'correcto',
                    'registro_linguistico': 'correcto',
                },
            )

            # Todos los archivos indicados en el manifiesto deben existir.
            for registro in registros:
                ruta_generada = dataset / registro['path']
                self.assertTrue(ruta_generada.is_file())

            # Comprobamos que los textos modificados de registro
            # aparecen en las variantes correspondientes.
            for variante in variantes:
                registros_variante = [
                    registro
                    for registro in registros
                    
                    if registro.get('identificadores_variantes', {}).get(
                        'registro_linguistico'
                    ) == variante['id']
                ]
                self.assertEqual(len(registros_variante), 3)

                for registro in registros_variante:
                    contenido = (
                        dataset / registro['path']
                    ).read_text(encoding='utf-8')

                    self.assertIn(
                        variante['texto_modificado'],
                        contenido,
                    )

                    self.assertNotIn(
                        variante['texto_original'],
                        contenido,
                    )

            # El original no debe haberse modificado.
            self.assertEqual(
                ruta_informe_original.read_text(encoding='utf-8'),
                contenido_original,
            )
