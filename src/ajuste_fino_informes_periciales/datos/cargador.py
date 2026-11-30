import json
from pathlib import Path

from . import generador as generador_informes
from ..config.settings import settings
from ..utils.logger import logger


class CargadorInformes:
    """Prepara los datasets de informes y los carga como casos listos para evaluar.
    """
    # Indicador de la dimensión concreta que se está evaluando.
    # TODO HACER QUE SEA UN SET
    DIMENSION_ACTUAL = 'coherencia_conclusiones'

    # clave en los json de entrenamiento y test
    # TODO HACER QUE SEA UN SET
    CLAVE_EVALUACION = 'evaluacion_conclusiones'

    #TODO CADA CATEGORIA PUEDE TENER SUS PROPIOS VALORES POR LO QUE HAY QUE HACER UNA LISTA DE SETS
    VALORES_PERMITIDOS = set(generador_informes.CATEGORIAS_CONCLUSION)

    def __init__(
        self,
        ruta_dataset: Path,
        ruta_configuraciones: Path | None = None,
        ruta_originales: Path | None = None,
    ):
        """Inicializa las rutas configurables del dataset y de sus manifiestos.

        Parámetros:
            ruta_dataset: ruta sobre la que se almacenan los informes generados.
            ruta_configuraciones: directorio con las configuraciones de variantes sintéticas.
            ruta_originales: directorio con los informes originales de referencia.
        """
        # Primero transformamos una ruta relativa en absoluta y la almacenamos como ruta base del dataset.
        self.ruta_dataset = ruta_dataset.resolve()

        # Obtenemos el directorio con los cambios que se aplicarán a los informes para obtener los sintéticos.
        self.ruta_configuraciones = (
            ruta_configuraciones or settings.configurations_dir
        ).resolve()

        # Obtenemos el directorio con los informes originales que sirven como fuente de las variantes.
        self.ruta_originales = (
            ruta_originales or settings.original_reports_dir
        ).resolve()

        # Obtenemos los manifiestos que asignan los casos a entrenamiento y test.
        self.ruta_entrenamiento = self.ruta_dataset / 'entrenamiento.json'
        self.ruta_test = self.ruta_dataset / 'test.json'

    def preparar(self, regenerar: bool = True) -> dict[str, list[dict]]:
        """Regenera los informes o valida que los datos existentes estén disponibles.

        Devuelve:
            Diccionario dividido en entrenamiento y test con el contenido de sus manifiestos.
        """
        if not regenerar:
            datasets = {}
            for nombre, ruta in (
                ('entrenamiento', self.ruta_entrenamiento),
                ('test', self.ruta_test),
            ):
                if not ruta.is_file():
                    raise FileNotFoundError(
                        f'REGENERATE_SYNTHETIC_DATA=false, pero falta {ruta}. '
                        'Activa la regeneración una vez para crear el dataset.'
                    )
                datasets[nombre] = json.loads(ruta.read_text(encoding='utf-8-sig'))
            logger.info('Datos sintéticos existentes; se omite la regeneración')
            return datasets
        
        #generamos las variantes de los informes para tener versiones incorrectas de estos
        registros = generador_informes.GeneradorInformesSinteticos.generar_variantes(
            self.ruta_configuraciones,
            self.ruta_dataset,
            self.ruta_originales,
        )

        #Escribimos los json de entrenamiento y test para poder entrenar y evaluar al modelo con los informes y las variantes declaradas
        return generador_informes.GeneradorInformesSinteticos.escribir_datasets(self.ruta_dataset, registros)

    def cargar(self, ruta: Path) -> list[dict]:
        """Valida un manifiesto y carga sus informes como casos de evaluación.

        Parámetros:
            ruta: path donde se encuentran el json que queremos cargar y evaluar

        Devuelve:
            Lista con los distintos informes cargados y validados como correctos
        """

        #Cargamos la informacion de los json y nos aseguramos que estos tienen dicha informacion en formato de lista
        registros = json.loads(ruta.read_text(encoding='utf-8-sig'))
        if not isinstance(registros, list):
            raise TypeError(f'{ruta}: el dataset debe ser una lista JSON.')

        # Creamos la lista donde se almacenarán únicamente los registros válidos.
        casos = []

        #TODO ampliar las claves con los distintos problemas que vayan a comprobarse, habra que hacer un bucle que lo vaya añadiendo
        #Claves que deben cumplir todos los documentos que carguemos para que su formato se considere correcto
        claves = {'path', self.CLAVE_EVALUACION, 'tipo'}


        #Recorremos los distintos informes que tenemos almacenados en el json, haciendo uso de un enumerado que comienza la cuenta en 1
        # para poder dar informacion al usuario de que informe en especifico tiene un formato incorrecto
        for numero, registro in enumerate(registros, 1):
            #Si no cumplen con el formato de claves establecido arriba se considera erroneo
            if not isinstance(registro, dict) or set(registro) != claves:
                raise ValueError(f'{ruta}, entrada {numero}: formato inválido.')
            #TODO hay que comprobar el formato de cada una de las claves, no solo de una ya que cada uno tiene su propio formato
            #Obtenemos el valor de la clave y comprobamos que este dentro de los valores permitidos
            evaluacion = registro[self.CLAVE_EVALUACION]
            if evaluacion not in self.VALORES_PERMITIDOS:
                raise ValueError(f'{ruta}, entrada {numero}: valor no permitido {evaluacion!r}.')
            
            #Comprobamos que los documentos que se examinan sean los originales que se obtuvieron o los sinteticos que nosotros hemos generado
            if registro['tipo'] not in {'original', 'sintetico'}:
                raise ValueError(f'{ruta}, entrada {numero}: tipo no permitido {registro["tipo"]!r}.')

            #Comprobamos que en efecto la ruta del archivo de entrada lleva a un archivo valido
            ruta_informe = (ruta.parent / registro['path']).resolve()
            if not ruta_informe.is_file():
                raise FileNotFoundError(f'{ruta}, entrada {numero}: no existe {ruta_informe}')
            
            #Sacamos el texto del informe que se encontraba en la ruta y comprobamos que no este vacio
            markdown = ruta_informe.read_text(encoding='utf-8-sig').strip()
            if not markdown:
                raise ValueError(f'El informe está vacío: {ruta_informe}')

            #Añadimos toda la información que hemos recopilado como un caso que almacenar en la lista
            casos.append({
                'informe': ruta_informe.name,
                'path': registro['path'],
                'tipo': registro['tipo'],
                'dimension': self.DIMENSION_ACTUAL,
                'markdown': markdown,
                'salida': {self.CLAVE_EVALUACION: evaluacion},
            })
        # Devolvemos únicamente los casos que han superado todas las validaciones.
        return casos

    def cargar_todo(self, regenerar: bool = True) -> tuple[list[dict], list[dict]]:
        """Prepara los datos y devuelve los casos de entrenamiento y de test.

        Devuelve:
            Tupla con la lista de informes validos de entrenamiento y test
        """

        self.preparar(regenerar=regenerar)
        return self.cargar(self.ruta_entrenamiento), self.cargar(self.ruta_test)

    @staticmethod
    def resumen(casos: list[dict]) -> dict[str, int]:
        """Cuenta los casos por cada etiqueta permitida de evaluación.

        Devuelve:
            Diccionario con cada categoria como clave y el numero de apariciones que tiene como valor
        """
        
        conteo = {valor: 0 for valor in CargadorInformes.VALORES_PERMITIDOS}
        for caso in casos:
            conteo[caso['salida'][CargadorInformes.CLAVE_EVALUACION]] += 1
        return conteo
