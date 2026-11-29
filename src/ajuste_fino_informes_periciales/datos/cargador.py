import json
from importlib import reload
from pathlib import Path

from . import generador as generador_informes
from ..config.settings import settings
from ..utils.logger import logger


class CargadorInformes:
    """Prepara los datasets de informes y los carga como casos listos para evaluar.
    """
    # indicador de lo que estamos evaluando
    DIMENSION_ACTUAL = 'coherencia_conclusiones'

    # clave en los json de entrenamiento y test
    CLAVE_EVALUACION = 'evaluacion_conclusiones'
    VALORES_PERMITIDOS = set(generador_informes.CATEGORIAS_CONCLUSION)

    def __init__(
        self,
        ruta_dataset: Path,
        ruta_configuraciones: Path | None = None,
        ruta_originales: Path | None = None,
    ):
        """Inicializa las rutas configurables del dataset y de sus manifiestos."""
        self.ruta_dataset = ruta_dataset.resolve()
        self.ruta_configuraciones = (
            ruta_configuraciones or settings.configurations_dir
        ).resolve()
        self.ruta_originales = (
            ruta_originales or settings.original_reports_dir
        ).resolve()
        self.ruta_entrenamiento = self.ruta_dataset / 'entrenamiento.json'
        self.ruta_test = self.ruta_dataset / 'test.json'

    def preparar(self, regenerar: bool = True) -> dict[str, list[dict]]:
        """Regenera los informes o valida que los datos existentes estén disponibles."""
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

        modulo = reload(generador_informes)
        generador = modulo.GeneradorInformesSinteticos
        registros = generador.generar_variantes(
            self.ruta_configuraciones,
            self.ruta_dataset,
            self.ruta_originales,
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

    def cargar_todo(self, regenerar: bool = True) -> tuple[list[dict], list[dict]]:
        """Carga los datos, regenerándolos previamente solo cuando se solicite."""
        self.preparar(regenerar=regenerar)
        return self.cargar(self.ruta_entrenamiento), self.cargar(self.ruta_test)

    @staticmethod
    def resumen(casos: list[dict]) -> dict[str, int]:
        """Cuenta los casos por cada etiqueta permitida de evaluación."""
        conteo = {valor: 0 for valor in CargadorInformes.VALORES_PERMITIDOS}
        for caso in casos:
            conteo[caso['salida'][CargadorInformes.CLAVE_EVALUACION]] += 1
        return conteo
