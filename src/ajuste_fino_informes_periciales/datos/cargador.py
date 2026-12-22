import json
from pathlib import Path

from ..dimensiones.conclusiones_data import CONCLUSION_VALUES


class CargadorInformes:
    """Valida y carga los manifiestos de entrenamiento, validación y test."""
    # Indicador de la dimensión concreta que se está evaluando.
    # TODO HACER QUE SEA UN SET
    DIMENSION_ACTUAL = 'coherencia_conclusiones'

    # clave en los json de entrenamiento y test
    # TODO HACER QUE SEA UN SET
    CLAVE_EVALUACION = 'evaluacion_conclusiones'

    #TODO CADA CATEGORIA PUEDE TENER SUS PROPIOS VALORES POR LO QUE HAY QUE HACER UNA LISTA DE SETS
    VALORES_PERMITIDOS = set(CONCLUSION_VALUES)

    def __init__(
        self,
        ruta_dataset: Path,
    ):
        """Inicializa únicamente las rutas de lectura del dataset.

        Parámetros:
            ruta_dataset: ruta sobre la que se almacenan los informes generados.
        """
        self.ruta_dataset = ruta_dataset.resolve()
        self.ruta_entrenamiento = self.ruta_dataset / 'entrenamiento.json'
        self.ruta_validacion = self.ruta_dataset / 'validacion.json'
        self.ruta_test = self.ruta_dataset / 'test.json'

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

        claves_legacy = {'path', self.CLAVE_EVALUACION, 'tipo'}
        claves_multidimensional = {'path', 'evaluacion_dimensiones', 'tipo'}


        #Recorremos los distintos informes que tenemos almacenados en el json, haciendo uso de un enumerado que comienza la cuenta en 1
        # para poder dar informacion al usuario de que informe en especifico tiene un formato incorrecto
        for numero, registro in enumerate(registros, 1):
            #Si no cumplen con el formato de claves establecido arriba se considera erroneo
            if (
                not isinstance(registro, dict)
                or (
                    set(registro) != claves_legacy
                    and set(registro) != claves_multidimensional
                )
            ):
                raise ValueError(f'{ruta}, entrada {numero}: formato inválido.')
            if 'evaluacion_dimensiones' in registro:
                evaluaciones = registro['evaluacion_dimensiones']
                if not isinstance(evaluaciones, dict) or not evaluaciones:
                    raise ValueError(
                        f'{ruta}, entrada {numero}: evaluacion_dimensiones inválida.'
                    )
                if 'conclusion' not in evaluaciones:
                    raise ValueError(
                        f'{ruta}, entrada {numero}: falta la dimensión conclusion.'
                    )
                evaluacion = evaluaciones['conclusion']
                salida = {
                    f'evaluacion_{dimension}': valor
                    for dimension, valor in evaluaciones.items()
                }
            else:
                evaluacion = registro[self.CLAVE_EVALUACION]
                salida = {self.CLAVE_EVALUACION: evaluacion}
            if evaluacion not in self.VALORES_PERMITIDOS:
                raise ValueError(
                    f'{ruta}, entrada {numero}: valor no permitido {evaluacion!r}.'
                )
            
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
                'salida': salida,
            })
        # Devolvemos únicamente los casos que han superado todas las validaciones.
        return casos

    def cargar_todo(self) -> tuple[list[dict], list[dict], list[dict]]:
        """Carga los tres conjuntos sin generar ni modificar archivos.

        Devuelve:
            Tupla con entrenamiento, validación y test.
        """

        return (
            self.cargar(self.ruta_entrenamiento),
            self.cargar(self.ruta_validacion),
            self.cargar(self.ruta_test),
        )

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
