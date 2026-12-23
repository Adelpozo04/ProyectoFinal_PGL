import tempfile
import unittest
from pathlib import Path

import clean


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

#Se ejecutan todos los test de la clase recien creada
if __name__ == '__main__':
    unittest.main()
