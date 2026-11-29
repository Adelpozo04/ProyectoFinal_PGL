import json
from importlib import reload
from pathlib import Path

from . import generador_informes_sinteticos as generador_informes


class CargadorInformes:
    """Prepara los datasets de informes y los carga como casos listos para evaluar.
    """
    # indicador de lo que estamos evaluando
    # TODO HACER QUE SEA UN SET
    DIMENSION_ACTUAL = 'coherencia_conclusiones'

    # clave en los json de entrenamiento y test
    # TODO HACER QUE SEA UN SET
    CLAVE_EVALUACION = 'evaluacion_conclusiones'
    VALORES_PERMITIDOS = set(generador_informes.CATEGORIAS_CONCLUSION)

    def __init__(self, ruta_dataset: Path):
        """Inicializa las rutas del dataset y de sus manifiestos.

        Parámetros:
            ruta_dataset: ruta sobre la que se almacenaran los distintos informes que se generen
        """

        #Primero transformamos una ruta relativa a absoluta y la almacenamos como variable de la clase
        self.ruta_dataset = ruta_dataset.resolve()

        #Obtenemos la raiz del proyecto mediante navegacion sobre la ruta en la que se encuentra, basicamente asumimos que la raiz del
        # proyecto esta en dos directorios anteriores al que nos encontramos
        #TODO Cambiar esta navegacion de rutas por una ruta fija sobre la que basarse ya que esto es muy sensible a cambios
        raiz_proyecto = Path(__file__).resolve().parents[1]

        #Obtenemos el directorio donde estan los distintos cambios que queremos aplicar a nuestros informes para obtener los sinteticos
        self.ruta_configuraciones = raiz_proyecto / 'configuraciones_variaciones_sinteticas'
        #Obtenemos el archivo con los informes de entrenamiento
        self.ruta_entrenamiento = self.ruta_dataset / 'entrenamiento.json'
        #Obtenemos el archivo con los informes de testeo
        self.ruta_test = self.ruta_dataset / 'test.json'

    def preparar(self) -> dict[str, list[dict]]:
        """Regenera los informes sintéticos y escribe los manifiestos train/test."""
        modulo = reload(generador_informes)
        generador = modulo.GeneradorInformesSinteticos
        registros = generador.generar_variantes(
            self.ruta_configuraciones,
            self.ruta_dataset,
        )
        return generador.escribir_datasets(self.ruta_dataset, registros)

    def cargar(self, ruta: Path) -> list[dict]:
        """Valida un manifiesto y carga sus informes como casos de evaluación."""
        registros = json.loads(ruta.read_text(encoding='utf-8-sig'))
        if not isinstance(registros, list):
            raise TypeError(f'{ruta}: el dataset debe ser una lista JSON.')

        casos = []
        claves = {'path', self.CLAVE_EVALUACION, 'tipo'}
        for numero, registro in enumerate(registros, 1):
            if not isinstance(registro, dict) or set(registro) != claves:
                raise ValueError(f'{ruta}, entrada {numero}: formato inválido.')
            evaluacion = registro[self.CLAVE_EVALUACION]
            if evaluacion not in self.VALORES_PERMITIDOS:
                raise ValueError(f'{ruta}, entrada {numero}: valor no permitido {evaluacion!r}.')
            if registro['tipo'] not in {'original', 'sintetico'}:
                raise ValueError(f'{ruta}, entrada {numero}: tipo no permitido {registro["tipo"]!r}.')

            ruta_informe = (ruta.parent / registro['path']).resolve()
            if not ruta_informe.is_file():
                raise FileNotFoundError(f'{ruta}, entrada {numero}: no existe {ruta_informe}')
            markdown = ruta_informe.read_text(encoding='utf-8-sig').strip()
            if not markdown:
                raise ValueError(f'El informe está vacío: {ruta_informe}')

            casos.append({
                'informe': ruta_informe.name,
                'path': registro['path'],
                'tipo': registro['tipo'],
                'dimension': self.DIMENSION_ACTUAL,
                'markdown': markdown,
                'salida': {self.CLAVE_EVALUACION: evaluacion},
            })
        return casos

    def cargar_todo(self) -> tuple[list[dict], list[dict]]:
        """Prepara los datos y devuelve los casos de entrenamiento y de test."""
        self.preparar()
        return self.cargar(self.ruta_entrenamiento), self.cargar(self.ruta_test)

    @staticmethod
    def resumen(casos: list[dict]) -> dict[str, int]:
        """Cuenta los casos por cada etiqueta permitida de evaluación."""
        conteo = {valor: 0 for valor in CargadorInformes.VALORES_PERMITIDOS}
        for caso in casos:
            conteo[caso['salida'][CargadorInformes.CLAVE_EVALUACION]] += 1
        return conteo
