import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Permite importar el generador desde su directorio padre al ejecutar este test directamente.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import clean
from scripts import generador_informes_sinteticos as generador


Generador = generador.GeneradorInformesSinteticos


class GenerarVariantesTest(unittest.TestCase):
    def test_genera_las_dos_categorias_alternativas_y_etiqueta_tipo(self):
        conclusiones = {
            'correcto': '## RESULTADOS\n\nEl resultado está respaldado.\n\n',
            'incorrecto': '## RESULTADOS\n\nEl resultado contradice el informe.\n\n',
            'no se puede determinar': (
                '## RESULTADOS\n\nEl informe no aporta datos para determinarlo.\n\n'
            ),
        }
        informes = {
            'NT_Informe pericial sobre humedades.md': 'incorrecto',
            'informe_correcto.md': 'correcto',
            'informe_indeterminado.md': 'no se puede determinar',
        }

        with tempfile.TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            ruta_configuraciones = raiz / 'configuraciones_variaciones_sinteticas'
            ruta_originales = raiz / 'datos' / 'informes' / 'originales'
            ruta_dataset = ruta_originales.parent
            ruta_configuraciones.mkdir(parents=True)
            ruta_originales.mkdir(parents=True)

            for nombre, categoria_original in informes.items():
                contenido = (
                    'Antecedentes.\n\n'
                    f'{conclusiones[categoria_original]}'
                    '## SIGUIENTE\nContenido posterior.\n'
                )
                (ruta_originales / nombre).write_text(contenido, encoding='utf-8')
                conclusion_config = {
                    'inicio': '## RESULTADOS',
                    'fin': '## SIGUIENTE',
                    'categoria_original': categoria_original,
                }
                for categoria, texto in conclusiones.items():
                    clave = generador.CLAVES_CONCLUSION[categoria]
                    if categoria == categoria_original:
                        if nombre != 'informe_correcto.md':
                            conclusion_config[clave] = ''
                    else:
                        conclusion_config[clave] = texto.split('\n')
                configuracion = {
                    'archivo_original': (
                        '' if nombre == 'informe_indeterminado.md' else nombre
                    ),
                    'conclusion': conclusion_config,
                }
                (ruta_configuraciones / f'{Path(nombre).stem}.json').write_text(
                    json.dumps(configuracion, ensure_ascii=False),
                    encoding='utf-8',
                )

            ruta_sinteticos = ruta_dataset / 'sinteticos'
            ruta_sinteticos.mkdir()
            (ruta_sinteticos / 'obsoleto.md').write_text('obsoleto', encoding='utf-8')

            with patch.object(
                generador,
                'NOMBRES_TEST',
                {'NT_Informe pericial sobre humedades.md'},
            ):
                registros = Generador.generar_variantes(
                    ruta_configuraciones,
                    ruta_dataset,
                )
                datasets = Generador.escribir_datasets(ruta_dataset, registros)

            self.assertEqual(len(registros), 9)
            self.assertFalse((ruta_sinteticos / 'obsoleto.md').exists())
            self.assertFalse((ruta_dataset / 'correctos').exists())
            for nombre, categoria_original in informes.items():
                registros_informe = [r for r in registros if r['fuente'] == nombre]
                self.assertEqual(
                    {r['evaluacion_conclusiones'] for r in registros_informe},
                    set(conclusiones),
                )
                self.assertEqual(
                    sum(r['tipo'] == 'original' for r in registros_informe),
                    1,
                )
                self.assertEqual(
                    sum(r['tipo'] == 'sintetico' for r in registros_informe),
                    2,
                )
                for registro in registros_informe:
                    self.assertEqual(registro['ruta'].parent, ruta_dataset / 'sinteticos')
                    if registro['tipo'] == 'sintetico':
                        texto = registro['ruta'].read_text(encoding='utf-8')
                        self.assertIn(
                            conclusiones[registro['evaluacion_conclusiones']],
                            texto,
                        )
                    else:
                        copia = (
                            ruta_dataset
                            / 'sinteticos'
                            / f'{Path(nombre).stem}{generador.SUFIJO_ORIGINAL}'
                        )
                        self.assertEqual(registro['ruta'], copia)
                        self.assertEqual(
                            copia.read_bytes(),
                            (ruta_originales / nombre).read_bytes(),
                        )

            self.assertEqual((len(datasets['entrenamiento']), len(datasets['test'])), (6, 3))
            for nombre_dataset, entradas in datasets.items():
                self.assertEqual(
                    json.loads(
                        (ruta_dataset / f'{nombre_dataset}.json').read_text(
                            encoding='utf-8'
                        )
                    ),
                    entradas,
                )
                for entrada in entradas:
                    self.assertIn(entrada['tipo'], {'original', 'sintetico'})
                    self.assertEqual(
                        set(entrada),
                        {'path', 'evaluacion_conclusiones', 'tipo'},
                    )
                claves_orden = [
                    (entrada['evaluacion_conclusiones'], entrada['tipo'])
                    for entrada in entradas
                ]
                self.assertEqual(
                    claves_orden,
                    sorted(
                        claves_orden,
                        key=lambda entrada: (
                            generador.CATEGORIAS_CONCLUSION.index(entrada[0]),
                            {'original': 0, 'sintetico': 1}[entrada[1]],
                        ),
                    ),
                )


class LimpiarDatosTest(unittest.TestCase):
    def test_elimina_solo_informes_sinteticos_y_manifiestos(self):
        with tempfile.TemporaryDirectory() as temporal:
            ruta_dataset = Path(temporal) / 'datos' / 'informes'
            ruta_sinteticos = ruta_dataset / 'sinteticos'
            ruta_sinteticos.mkdir(parents=True)
            (ruta_sinteticos / 'variante.md').write_text('generado', encoding='utf-8')
            ruta_generados_anteriores = ruta_dataset / 'generados'
            ruta_generados_anteriores.mkdir()
            (ruta_generados_anteriores / 'obsoleto.md').write_text(
                'generado anterior',
                encoding='utf-8',
            )

            ruta_originales = ruta_dataset / 'originales'
            ruta_originales.mkdir()
            (ruta_originales / 'fuente.md').write_text('original', encoding='utf-8')
            for nombre in ('entrenamiento.json', 'test.json'):
                (ruta_dataset / nombre).write_text('[]', encoding='utf-8')

            clean.limpiar_datos(ruta_dataset)
            clean.limpiar_datos(ruta_dataset)

            self.assertFalse(ruta_sinteticos.exists())
            self.assertFalse(ruta_generados_anteriores.exists())
            self.assertFalse((ruta_dataset / 'entrenamiento.json').exists())
            self.assertFalse((ruta_dataset / 'test.json').exists())
            self.assertTrue((ruta_originales / 'fuente.md').is_file())


if __name__ == '__main__':
    unittest.main()
