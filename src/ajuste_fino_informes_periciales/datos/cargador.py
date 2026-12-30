import json
from collections.abc import Iterable
from pathlib import Path

from ..core import DimensionSpec
from ..dimension_factory import DimensionFactory


class CargadorInformes:
    """Valida y carga los manifiestos de entrenamiento, validación y test."""

    def __init__(
        self,
        ruta_dataset: Path,
        dimension_specs: Iterable[DimensionSpec] | None = None,
        completar_dimensiones_correctas: bool = False,
    ):
        """Inicializa las rutas y las especificaciones de dimensiones.

        Parámetros:
            ruta_dataset: ruta sobre la que se almacenan los informes generados.
            dimension_specs: dimensiones que puede cargar. Si se omite, se
                descubren las dimensiones registradas en ``DimensionFactory``.
        """
        self.ruta_dataset = ruta_dataset.resolve()
        self.ruta_entrenamiento = self.ruta_dataset / 'entrenamiento.json'
        self.ruta_validacion = self.ruta_dataset / 'validacion.json'
        self.ruta_test = self.ruta_dataset / 'test.json'
        self.completar_dimensiones_correctas = completar_dimensiones_correctas
        if dimension_specs is None:
            dimension_specs = (
                handler.spec for handler in DimensionFactory().CreateDimensions()
            )
        self._especificaciones = {spec.id: spec for spec in dimension_specs}
        if not self._especificaciones:
            raise ValueError('Debe indicarse al menos una dimensión.')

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

        for numero, registro in enumerate(registros, 1):
            if not isinstance(registro, dict):
                raise ValueError(f'{ruta}, entrada {numero}: formato inválido.')
            if set(registro) != {'path', 'evaluacion_dimensiones', 'tipo'}:
                raise ValueError(f'{ruta}, entrada {numero}: formato inválido.')
            evaluaciones = registro['evaluacion_dimensiones']
            if not isinstance(evaluaciones, dict) or not evaluaciones:
                raise ValueError(
                    f'{ruta}, entrada {numero}: evaluacion_dimensiones inválida.'
                )
            dimensiones_esperadas = set(self._especificaciones)
            dimensiones_registro = set(evaluaciones)
            desconocidas = dimensiones_registro - dimensiones_esperadas
            faltantes = dimensiones_esperadas - dimensiones_registro
            if desconocidas or (
                faltantes and not self.completar_dimensiones_correctas
            ):
                raise ValueError(
                    f'{ruta}, entrada {numero}: se esperaban exactamente las '
                    f'dimensiones {sorted(dimensiones_esperadas)}.'
                )
            if faltantes:
                sin_categoria_correcta = [
                    dimension_id
                    for dimension_id in faltantes
                    if 'correcto'
                    not in self._especificaciones[dimension_id].valores_permitidos
                ]
                if sin_categoria_correcta:
                    raise ValueError(
                        f'{ruta}, entrada {numero}: no se pueden completar las '
                        f'dimensiones {sorted(sin_categoria_correcta)} como correcto.'
                    )
                evaluaciones = {
                    **{
                        dimension_id: 'correcto'
                        for dimension_id in faltantes
                    },
                    **evaluaciones,
                }
            for dimension_id, valor in evaluaciones.items():
                if valor not in self._especificaciones[
                    dimension_id
                ].valores_permitidos:
                    raise ValueError(
                        f'{ruta}, entrada {numero}: valor no permitido para '
                        f'{dimension_id}: {valor!r}.'
                    )
            salida = dict(evaluaciones)
            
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

    def cargar_entrenamiento_validacion(
        self,
    ) -> tuple[list[dict], list[dict]]:
        """Carga los conjuntos usados durante entrenamiento y medición.

        El conjunto de test permanece excluido para no utilizarlo al seleccionar
        o medir modelos durante el ciclo de desarrollo.
        """

        return (
            self.cargar(self.ruta_entrenamiento),
            self.cargar(self.ruta_validacion),
        )

    def resumen(self, casos: list[dict]) -> dict:
        """Cuenta las etiquetas cargadas, separadas por dimensión.

        Devuelve un diccionario anidado por id de dimensión.
        """

        conteos = {
            dimension_id: {
                valor: 0 for valor in spec.valores_permitidos
            }
            for dimension_id, spec in self._especificaciones.items()
        }
        for caso in casos:
            for dimension_id, valor in caso['salida'].items():
                conteos[dimension_id][valor] += 1
        return conteos
