import json
import tempfile
import unittest
from pathlib import Path

from scripts.cargador_informes import CargadorInformes

class CargarInformesTest(unittest.TestCase):
    """
    Pruebas unitarias para la creacion y almacenado de informes periciales.
    """

    def test_carga_manifiesto_como_caso_de_evaluacion(self):
        """
        Prueba sobre 
        """

        #Primero se crea una clase temporal sobre la que haremos las distintas pruebas. Una vez salgamos del ambito de with se 
        # eliminaran dichas carpetas junto a su contenido
        with tempfile.TemporaryDirectory() as temporal:

            #Declaramos la ruta temporal como raiz principal
            ruta_dataset = Path(temporal)

            #Establecemos la ruta donde se almacenara un informe de ejemplo. Este se rellenará directamente
            ruta_informe = ruta_dataset / 'sinteticos' / 'informe.md'
            ruta_informe.parent.mkdir()
            ruta_informe.write_text('  Informe pericial.  \n', encoding='utf-8') #Rellenado del informe

            #Ahora nos creamos un archivo json sobre el que se volcara la informacion del archivo recien creado
            ruta_manifest = ruta_dataset / 'entrenamiento.json'
            ruta_manifest.write_text(
                json.dumps([{
                    'path': 'sinteticos/informe.md',
                    'evaluacion_conclusiones': 'correcto',
                    'tipo': 'sintetico',
                }]),
                encoding='utf-8',
            )

            #Hacemos la carga del informe mediante la clase de Cargador de Informes
            cargador = CargadorInformes(ruta_dataset)
            # Y tambien cargaremos los datos referentes a dicho informe
            casos = cargador.cargar(ruta_manifest)

            #Comprobamos que el cargador de informes ha rellenado todos los apartados correctamente con lo que se esperaba
            self.assertEqual(casos, [{
                'informe': 'informe.md',
                'path': 'sinteticos/informe.md',
                'tipo': 'sintetico',
                'dimension': 'coherencia_conclusiones',
                'markdown': 'Informe pericial.',
                'salida': {'evaluacion_conclusiones': 'correcto'},
            }])

            #Comprobamos que el numero de casos corresponda al numero que nosotros hemos anyadido
            self.assertEqual(cargador.resumen(casos), {
                'correcto': 1,
                'incorrecto': 0,
                'no se puede determinar': 0,
            })

#Se ejecutan todos los test de la clase recien creada
if __name__ == '__main__':
    unittest.main()
