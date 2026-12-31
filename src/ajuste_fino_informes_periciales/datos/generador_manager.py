"""Orquestación de la generación de datasets sintéticos multidimensionales.

Este módulo separa dos fases deliberadamente:

1. planificación: leer y validar configuraciones, asignar splits y calcular todas
   las variantes;
2. persistencia: escribir los Markdown y los manifiestos.

La separación permite detectar errores de configuración, generación o colisión de
identificadores antes de borrar o crear los datos sintéticos anteriores. El manager no
conoce las reglas internas de una dimensión; delega la validación y la modificación
del texto en los :class:`DimensionHandler` que recibe al construirse.
"""

import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config.combinations_config import CombinationsConfig, MixingConfig
from ..core import DimensionHandler
from ..utils.logger import logger
from .conflictos_configuracion_error import ConflictosConfiguracionError
from .selector_combinaciones import (
    Combinacion,
    OpcionVarianteDimension,
    seleccionar_combinaciones,
)

SPLITS = ('entrenamiento', 'validacion', 'test')
RUTA_INFORMES_ORIGINALES = Path('datos') / 'informes' / 'originales'
RUTA_SINTETICOS = Path('sinteticos')


@dataclass(frozen=True)
class ConfiguracionGeneracion:
    """Configuración de un informe ya cargada y validada.

    ``dimensiones`` contiene únicamente bloques que tienen handler y generador
    utilizables. ``contenido_original`` se lee una sola vez para que todas las
    combinaciones partan exactamente del mismo documento. ``mezclas`` restringe la
    política global solo para este informe.
    """

    ruta_configuracion: Path
    ruta_original: Path
    archivo_original: str
    dimensiones: dict[str, dict[str, Any]]
    contenido_original: str
    mezclas: MixingConfig = MixingConfig()


@dataclass(frozen=True)
class PlanVariante:
    """Resultado in-memory de una variante pendiente de escribir.

    El plan conserva el split al que pertenece el original, el contenido generado y
    las etiquetas de cada dimensión. De este modo la fase de persistencia no necesita
    volver a consultar configuraciones ni regenerar texto.
    """

    split: str
    archivo_original: str
    nombre: str
    contenido: str
    tipo: str
    evaluacion_dimensiones: dict[str, str]
    identificadores_variantes: dict[str, str]

    """
    def como_registro(self) -> dict[str, Any]:
        #Convierte el plan al formato exacto de una entrada de manifiesto.

        ruta_relativa = (Path('sinteticos') / self.nombre).as_posix()
        return {
            'path': ruta_relativa,
            'tipo': self.tipo,
            'evaluacion_dimensiones': self.evaluacion_dimensiones,
        }
    """
    def como_registro(self) -> dict[str, Any]:
        """Convierte el plan al formato exacto de una entrada de manifiesto."""

        ruta_relativa = (Path('sinteticos') / self.nombre).as_posix()

        registro = {
            'path': ruta_relativa,
            'tipo': self.tipo,
            'evaluacion_dimensiones': self.evaluacion_dimensiones,
        }

        if self.identificadores_variantes:
            registro['identificadores_variantes'] = (
                self.identificadores_variantes
            )

        return registro

class GeneradorManager:
    """Coordina la generación completa de variantes multidimensionales.

    El manager recibe todos los handlers disponibles y mantiene un índice por
    ``DimensionSpec.id``. La prioridad declarada por cada ``DimensionSpec`` define
    en qué orden se aplican sus generadores durante una combinación; el identificador
    resuelve empates de forma determinista.

    Responsabilidades del manager:

    - validar el contenedor común de los JSON de configuración;
    - seleccionar el validador y el generador correspondiente a cada dimensión;
    - dividir los informes originales entre entrenamiento, validación y test;
    - elegir las combinaciones de categorías según ``CombinationsConfig``;
    - asignar un UID determinista a cada combinación;
    - escribir los Markdown y los tres manifiestos.

    El reparto se realiza antes de generar variantes y a nivel de archivo original.
    Por ello, no existe data leakage causado por variantes equivalentes repartidas
    entre distintos splits.
    """

    def __init__(
        self,
        dimension_handlers: list[DimensionHandler],
        combinaciones: CombinationsConfig | None = None,
    ) -> None:
        """Indexa los handlers y valida la política de combinaciones.

        Sin ``combinaciones`` se genera el producto cartesiano completo.
        """

        self.dimension_handlers = sorted(
            dimension_handlers,
            key=lambda handler: (handler.spec.prioridad, handler.spec.id),
        )
        self._handlers_por_id: dict[str, DimensionHandler] = {}
        for handler in self.dimension_handlers:
            if handler.spec.id in self._handlers_por_id:
                raise ValueError(
                    f'Handler de dimensión duplicado: {handler.spec.id!r}.'
                )
            self._handlers_por_id[handler.spec.id] = handler

        self.combinaciones = combinaciones or CombinationsConfig()
        desconocidas = {
            dimension_id
            for grupo in self.combinaciones.groups
            for dimension_id in grupo
        } - set(self._handlers_por_id)
        if desconocidas:
            raise ValueError(
                'Los grupos de combinaciones usan dimensiones no registradas: '
                f'{sorted(desconocidas)}. Disponibles: '
                f'{sorted(self._handlers_por_id)}.'
            )

    @staticmethod
    def _validar_configuracion_global(
        datos: Any,
        ruta_configuracion: Path,
    ) -> dict[str, Any]:
        """Valida únicamente el contenedor común del JSON de un informe.

        Esta comprobación no interpreta ningún campo específico de una dimensión.
        Solo exige un objeto JSON con ``archivo_original`` y un objeto
        ``dimensiones``. Los bloques internos se delegan posteriormente a sus
        validadores específicos.
        """

        if not isinstance(datos, dict):
            raise ValueError(
                f'{ruta_configuracion}: la configuración debe ser un objeto JSON.'
            )
        faltantes = {'archivo_original', 'dimensiones'} - set(datos)
        if faltantes:
            raise ValueError(
                f'{ruta_configuracion}: faltan campos {sorted(faltantes)}.'
            )
        if not isinstance(datos['dimensiones'], dict):
            raise ValueError(
                f'{ruta_configuracion}: dimensiones debe ser un objeto JSON.'
            )
        return datos

    @staticmethod
    def _validar_archivo_original(
        nombre: Any,
        ruta_configuracion: Path,
        ruta_originales: Path,
    ) -> tuple[str, Path]:
        """Valida el nombre seguro del Markdown y comprueba que existe.

        El nombre no puede contener directorios ni rutas absolutas y debe terminar en
        ``.md``. Al devolver la ruta resuelta se garantiza que el contenido del
        original se leerá desde la carpeta indicada y no desde otra ubicación.
        """

        if not isinstance(nombre, str) or not nombre.strip():
            raise ValueError(
                f'{ruta_configuracion}: archivo_original debe ser texto no vacío.'
            )
        if Path(nombre).name != nombre or not nombre.endswith('.md'):
            raise ValueError(
                f'{ruta_configuracion}: archivo_original debe ser un nombre .md.'
            )

        ruta_original = (ruta_originales / nombre).resolve()
        if not ruta_original.is_file():
            raise FileNotFoundError(
                f'{ruta_configuracion}: no existe el original {ruta_original}.'
            )
        return nombre, ruta_original

    def _validar_dimensiones(
        self,
        dimensiones: dict[str, Any],
        ruta_configuracion: Path,
        ignorar_dimensiones_sin_handler: bool,
    ) -> dict[str, dict[str, Any]]:
        """Valida cada bloque dimensional con su ``ConfigValidator``.

        Para cada entrada de ``dimensiones``:

        1. busca un handler con el mismo identificador;
        2. delega únicamente ese bloque a su validador;
        3. comprueba que ``categoria_original`` está admitida por su ``DimensionSpec``;
        4. verifica que existe un generador sintético.

        Si falta el handler o el generador, el parámetro
        ``ignorar_dimensiones_sin_handler`` determina si la dimensión se omite o si
        la generación se detiene con un error.
        """

        validadas: dict[str, dict[str, Any]] = {}
        for dimension_id, configuracion in dimensiones.items():
            handler = self._handlers_por_id.get(dimension_id)
            if handler is None:
                mensaje = (
                    f'{ruta_configuracion}: no hay handler para la dimensión '
                    f'{dimension_id!r}.'
                )
                if ignorar_dimensiones_sin_handler:
                    continue
                raise ValueError(mensaje)

            try:
                configuracion_validada = handler.config_validator.validar(
                    configuracion
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f'{ruta_configuracion}, dimensión {dimension_id!r}: {error}'
                ) from error

            categoria_original = configuracion_validada.get('categoria_original')
            if categoria_original not in handler.spec.valores_permitidos:
                raise ValueError(
                    f'{ruta_configuracion}, dimensión {dimension_id!r}: '
                    f'categoria_original no permitida {categoria_original!r}.'
                )
            if handler.variant_generator is None:
                mensaje = (
                    f'{ruta_configuracion}: la dimensión {dimension_id!r} no '
                    'tiene generador sintético.'
                )
                if ignorar_dimensiones_sin_handler:
                    continue
                raise ValueError(mensaje)

            validadas[dimension_id] = configuracion_validada
        return validadas

    def _cargar_configuraciones(
        self,
        ruta_configuraciones: Path,
        ruta_originales: Path,
        ignorar_dimensiones_sin_handler: bool,
    ) -> list[ConfiguracionGeneracion]:
        """Lee todos los JSON y los transforma en configuraciones tipadas.

        Los archivos se procesan en orden de nombre para que la asignación de splits
        sea reproducible. También se rechaza que dos JSON apunten al mismo original.
        Un fallo en cualquier archivo impide que comience la escritura de resultados.
        """

        if not ruta_configuraciones.is_dir():
            raise FileNotFoundError(
                f'No existe la carpeta de configuraciones: {ruta_configuraciones}'
            )
        rutas = sorted(ruta_configuraciones.glob('*.json'))
        if not rutas:
            raise ValueError(
                f'No hay configuraciones JSON en {ruta_configuraciones}.'
            )

        configuraciones = []
        nombres_originales: set[str] = set()
        for ruta_configuracion in rutas:
            try:
                datos = json.loads(
                    ruta_configuracion.read_text(encoding='utf-8-sig')
                )
            except json.JSONDecodeError as error:
                raise ValueError(
                    f'{ruta_configuracion}: el contenido no es JSON válido.'
                ) from error

            datos = self._validar_configuracion_global(
                datos,
                ruta_configuracion,
            )
            nombre, ruta_original = self._validar_archivo_original(
                datos['archivo_original'],
                ruta_configuracion,
                ruta_originales,
            )
            if nombre in nombres_originales:
                raise ValueError(
                    f'{ruta_configuracion}: configuración duplicada para {nombre!r}.'
                )
            nombres_originales.add(nombre)

            dimensiones = self._validar_dimensiones(
                datos['dimensiones'],
                ruta_configuracion,
                ignorar_dimensiones_sin_handler,
            )
            if not dimensiones:
                logger.debug(
                    'Informe omitido por no configurar ninguna dimensión activa',
                    configuracion=ruta_configuracion.name,
                )
                continue
            configuraciones.append(
                ConfiguracionGeneracion(
                    ruta_configuracion=ruta_configuracion,
                    ruta_original=ruta_original,
                    archivo_original=nombre,
                    dimensiones=dimensiones,
                    contenido_original=ruta_original.read_text(encoding='utf-8-sig'),
                    mezclas=self._validar_mezclas(
                        datos,
                        dimensiones,
                        ruta_configuracion,
                    ),
                )
            )
        return configuraciones

    @staticmethod
    def _validar_mezclas(
        datos: dict[str, Any],
        dimensiones: dict[str, dict[str, Any]],
        ruta_configuracion: Path,
    ) -> MixingConfig:
        """Valida el bloque ``combinations`` opcional de un informe.

        Sus grupos solo pueden nombrar dimensiones configuradas en el propio informe.
        Las configuradas que no se van a generar se retiran de los grupos.
        """

        try:
            mezclas = MixingConfig.model_validate(datos.get('combinations', {}))
        except ValueError as error:
            raise ValueError(f'{ruta_configuracion}, combinations: {error}') from error
        desconocidas = {
            dimension_id for grupo in mezclas.groups for dimension_id in grupo
        } - set(datos['dimensiones'])
        if desconocidas:
            raise ValueError(
                f'{ruta_configuracion}, combinations: groups usa dimensiones que el '
                f'informe no configura: {sorted(desconocidas)}.'
            )
        return mezclas.sin_dimensiones(set(datos['dimensiones']) - set(dimensiones))

    @staticmethod
    def _cantidades_por_split(
        total: int,
        train: int | float,
        validation: int | float,
        test: int | float,
    ) -> dict[str, int]:
        """Convierte cantidades o proporciones en tamaños enteros de split.

        Acepta una de estas dos modalidades, sin mezclarlas:

        - tres enteros que suman exactamente ``total``;
        - tres proporciones ``float`` entre cero y uno que suman uno.

        En el modo proporcional, las partes enteras se calculan por truncamiento. Los
        elementos restantes se asignan a los splits con mayor fracción decimal, con
        el orden de ``SPLITS`` como desempate determinista. Así se conservan siempre
        todos los originales sin asignar fracciones de documentos.
        """

        valores = (train, validation, test)
        if any(isinstance(valor, bool) for valor in valores):
            raise ValueError('Las proporciones de splits no pueden ser booleanos.')

        if all(isinstance(valor, int) for valor in valores):
            cantidades = tuple(int(valor) for valor in valores)
            if any(valor < 0 for valor in cantidades):
                raise ValueError('Las cantidades de splits no pueden ser negativas.')
            if sum(cantidades) != total:
                raise ValueError(
                    'Las cantidades enteras deben sumar el número de configuraciones '
                    f'({total}).'
                )
            return dict(zip(SPLITS, cantidades))

        if all(isinstance(valor, float) for valor in valores):
            proporciones = tuple(float(valor) for valor in valores)
            if any(valor < 0 or valor > 1 for valor in proporciones):
                raise ValueError('Las proporciones de splits deben estar entre 0 y 1.')
            if abs(sum(proporciones) - 1.0) > 1e-9:
                raise ValueError('Las proporciones de splits deben sumar 1.')

            calculadas = [proporcion * total for proporcion in proporciones]
            cantidades = [int(cantidad) for cantidad in calculadas]
            restantes = total - sum(cantidades)
            prioridades = sorted(
                range(len(SPLITS)),
                key=lambda indice: (
                    -(calculadas[indice] - cantidades[indice]),
                    indice,
                ),
            )
            for indice in prioridades[:restantes]:
                cantidades[indice] += 1
            return dict(zip(SPLITS, cantidades))

        raise ValueError(
            'Los valores de split deben ser todos enteros o todos numéricos entre 0 y 1.'
        )

    @staticmethod
    def _split_por_configuracion(
        configuraciones: list[ConfiguracionGeneracion],
        cantidades: dict[str, int],
    ) -> dict[Path, str]:
        """Asigna un split a cada JSON de configuración.

        La unidad de reparto es el informe original, representado por su archivo de
        configuración. Las variantes todavía no existen en este punto, lo que
        garantiza que todas las combinaciones de un mismo original tengan el mismo
        split.
        """

        asignaciones: dict[Path, str] = {}
        indice = 0
        for split in SPLITS:
            cantidad = cantidades[split]
            for configuracion in configuraciones[indice:indice + cantidad]:
                asignaciones[configuracion.ruta_configuracion] = split
            indice += cantidad
        return asignaciones
    """
    @staticmethod
    def _uid(
        archivo_original: str,
        evaluacion_dimensiones: dict[str, str],
    ) -> str:
        #Calcula un identificador estable para una combinación dimensional.

        #El hash resume el nombre del original y todas las categorías finales. Se
        #serializa con orden de claves estable para que el UID no dependa del orden de
        #inserción de los diccionarios. Solo se conservan 16 caracteres hexadecimales,
        #suficientes para nombrar este dataset de forma compacta.

        resumen = json.dumps(
            {
                'archivo_original': archivo_original,
                'dimensiones': evaluacion_dimensiones,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        )
        return hashlib.sha256(resumen.encode('utf-8')).hexdigest()[:16]
    """

    @staticmethod
    def _uid(
        archivo_original: str,
        evaluacion_dimensiones: dict[str, str],
        identificadores_variantes: dict[str, str] | None = None,
    ) -> str:
        """Calcula un identificador estable para una combinación dimensional.

        El hash resume el nombre del original, las categorías finales y los
        identificadores de las variantes concretas aplicadas.
        """

        resumen = json.dumps(
            {
                'archivo_original': archivo_original,
                'dimensiones': evaluacion_dimensiones,
                'identificadores_variantes': identificadores_variantes or {},
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        )

        return hashlib.sha256(resumen.encode('utf-8')).hexdigest()[:16]


    @staticmethod
    def _obtener_opciones_dimension(
        handler: DimensionHandler,
        configuracion: dict[str, Any],
    ) -> list[OpcionVarianteDimension]:
        """Obtiene las opciones concretas de generación de una dimensión.

        Los generadores convencionales ofrecen una opción por categoría.
        Los generadores con generar_variantes() ofrecen la categoría original
        y cada una de sus variantes identificadas.
        """

        generador = handler.variant_generator

        if generador is None:
            raise RuntimeError(
                f'La dimensión {handler.spec.id!r} no tiene generador.'
            )

        generar_variantes = getattr(generador, 'generar_variantes', None)

        if callable(generar_variantes):
            opciones = [
                OpcionVarianteDimension(
                    categoria=configuracion['categoria_original']
                )
            ]

            opciones.extend(
                OpcionVarianteDimension(
                    categoria=variante['categoria'],
                    identificador=variante['id'],
                )
                for variante in configuracion['variantes']
            )

            return opciones

        return [
            OpcionVarianteDimension(categoria=categoria)
            for categoria in handler.spec.valores_permitidos
        ]


    def _combinaciones_permitidas(
        self,
        configuracion: ConfiguracionGeneracion,
    ) -> list[Combinacion]:
        """Enumera las combinaciones que admiten la política global y la del informe."""

        handlers = [
            handler
            for handler in self.dimension_handlers
            if handler.spec.id in configuracion.dimensiones
        ]
        dimension_ids = tuple(handler.spec.id for handler in handlers)
        opciones_por_dimension = [
            self._obtener_opciones_dimension(
                handler,
                configuracion.dimensiones[handler.spec.id],
            )
            for handler in handlers
        ]

        permitidas = []
        for opciones in itertools.product(*opciones_por_dimension):
            alteradas = tuple(
                dimension_id
                for dimension_id, opcion in zip(dimension_ids, opciones)
                if opcion.identificador is not None
                or opcion.categoria
                != configuracion.dimensiones[dimension_id]['categoria_original']
            )
            if self.combinaciones.permite(
                alteradas
            ) and configuracion.mezclas.permite(alteradas):
                permitidas.append(
                    Combinacion(
                        configuracion.archivo_original,
                        dimension_ids,
                        opciones,
                        alteradas,
                    )
                )
        return permitidas

    def _comprobar_conflictos(
        self,
        configuraciones: list[ConfiguracionGeneracion],
    ) -> None:
        """Prueba cada cambio y cada pareja permitida, y lanza todos los problemas.

        Se comprueban aunque el máximo por split fuera a descartarlos, de modo que el
        resultado no dependa de la selección. Una pareja también es incompatible si
        aplicar los dos cambios da el mismo texto que aplicar solo uno.
        """

        problemas = [
            problema
            for configuracion in configuraciones
            for problema in self._problemas_informe(configuracion)
        ]
        if problemas:
            raise ConflictosConfiguracionError(problemas)

    def _problemas_informe(
        self,
        configuracion: ConfiguracionGeneracion,
    ) -> list[str]:
        """Devuelve un problema por cada cambio o pareja que no se puede aplicar."""

        nombre = configuracion.ruta_configuracion.name
        original = configuracion.contenido_original
        individuales: dict[tuple[str, OpcionVarianteDimension], str] = {}
        problemas: dict[tuple[str, ...], str] = {}

        combinaciones = sorted(
            (
                combinacion
                for combinacion in self._combinaciones_permitidas(configuracion)
                if len(combinacion.alteradas) <= 2
            ),
            key=lambda combinacion: len(combinacion.alteradas),
        )
        for combinacion in combinaciones:
            alteradas = combinacion.alteradas
            if () in problemas:
                break
            if alteradas in problemas or any(
                (dimension_id,) in problemas for dimension_id in alteradas
            ):
                continue

            cambios = [
                cambio
                for cambio in zip(combinacion.dimension_ids, combinacion.opciones)
                if cambio[0] in alteradas
            ]
            try:
                contenido = self._planificar_variantes(
                    configuracion, '', [combinacion]
                )[0].contenido
            except ValueError as error:
                motivo = str(error).removeprefix(
                    f'{configuracion.ruta_configuracion}, '
                )
            else:
                if len(cambios) == 1:
                    individuales[cambios[0]] = contenido
                    continue
                perdidos = [
                    dimension_id
                    for (dimension_id, opcion), otro in zip(cambios, reversed(cambios))
                    if contenido == individuales[otro]
                    and individuales[dimension_id, opcion] != original
                ]
                if not perdidos:
                    continue
                motivo = f'el cambio de {perdidos[0]!r} se pierde'

            if len(alteradas) == 2:
                descripcion = (
                    f'{alteradas[0]!r} y {alteradas[1]!r} no se pueden cambiar juntas'
                )
            elif alteradas:
                descripcion = f'no se puede aplicar un cambio de {alteradas[0]!r}'
            else:
                descripcion = 'la configuración no coincide con el informe original'
            problemas[alteradas] = f'{nombre}: {descripcion} ({motivo})'

        return list(problemas.values())

    def _seleccionar_por_split(
        self,
        configuraciones: list[ConfiguracionGeneracion],
        asignaciones: dict[Path, str],
    ) -> dict[str, list[Combinacion]]:
        """Elige las combinaciones de cada informe respetando el máximo por split."""

        permitidas: dict[str, list[Combinacion]] = {split: [] for split in SPLITS}
        for configuracion in configuraciones:
            permitidas[asignaciones[configuracion.ruta_configuracion]].extend(
                self._combinaciones_permitidas(configuracion)
            )

        por_informe: dict[str, list[Combinacion]] = {
            configuracion.archivo_original: [] for configuracion in configuraciones
        }
        for split, candidatas in permitidas.items():
            try:
                elegidas = seleccionar_combinaciones(
                    candidatas,
                    self.combinaciones.limite(split),
                    self.combinaciones.min_per_change,
                    self.combinaciones.seed,
                )
            except ValueError as error:
                raise ValueError(f'Split {split!r}: {error}') from error
            for combinacion in elegidas:
                por_informe[combinacion.archivo_original].append(combinacion)
            logger.info(
                'Combinaciones seleccionadas',
                split=split,
                permitidas=len(candidatas),
                seleccionadas=len(elegidas),
            )

        self._avisar_ausentes_en_entrenamiento(permitidas)
        return por_informe

    @staticmethod
    def _avisar_ausentes_en_entrenamiento(
        permitidas: dict[str, list[Combinacion]],
    ) -> None:
        """Avisa de categorías que solo existen en informes de otros splits."""

        categorias = {
            split: {
                categoria
                for combinacion in combinaciones
                for categoria in combinacion.categorias
            }
            for split, combinaciones in permitidas.items()
        }
        ausentes = set().union(*categorias.values()) - categorias['entrenamiento']
        if categorias['entrenamiento'] and ausentes:
            logger.warning(
                'Hay categorías que no aparecen en ningún informe de entrenamiento',
                ausentes=[' / '.join(categoria) for categoria in sorted(ausentes)],
            )

    def _planificar_variantes(
        self,
        configuracion: ConfiguracionGeneracion,
        split: str,
        combinaciones: list[Combinacion] | None = None,
    ) -> list[PlanVariante]:
        """Crea en memoria las variantes de un informe original.

        Genera las combinaciones indicadas o, si se omiten, todas las permitidas.
        Conserva los identificadores de las variantes que ofrecen múltiples
        alternativas dentro de una misma categoría.
        """

        if combinaciones is None:
            combinaciones = self._combinaciones_permitidas(configuracion)
        planes = []

        for combinacion in combinaciones:
            opciones = combinacion.opciones
            handlers = [
                self._handlers_por_id[dimension_id]
                for dimension_id in combinacion.dimension_ids
            ]
            contenido = configuracion.contenido_original

            evaluacion_dimensiones = {
                handler.spec.id: opcion.categoria
                for handler, opcion in zip(handlers, opciones)
            }

            identificadores_variantes = {
                handler.spec.id: opcion.identificador
                for handler, opcion in zip(handlers, opciones)
                if opcion.identificador is not None
            }

            es_original = True

            for handler, opcion in zip(handlers, opciones):
                dimension_id = handler.spec.id
                configuracion_dimension = configuracion.dimensiones[dimension_id]
                generador = handler.variant_generator

                if generador is None:
                    raise RuntimeError(
                        f'La dimensión {dimension_id!r} perdió su generador.'
                    )

                try:
                    generar_variantes = getattr(
                        generador,
                        'generar_variantes',
                        None,
                    )

                    """
                    if callable(generar_variantes):
                        if opcion.identificador is not None:
                            variantes = generar_variantes(
                                contenido,
                                configuracion_dimension,
                            )

                            variante_seleccionada = next(
                                (
                                    variante
                                    for variante in variantes
                                    if variante['id'] == opcion.identificador
                                ),
                                None,
                            )

                            if variante_seleccionada is None:
                                raise ValueError(
                                    f'No se encontró la variante '
                                    f'{opcion.identificador!r}.'
                                )

                            contenido = variante_seleccionada['contenido']
                    """
                    if callable(generar_variantes):
                        if opcion.identificador is not None:
                            variantes = generar_variantes(
                                contenido,
                                configuracion_dimension,
                            )

                            variante_seleccionada = next(
                                (
                                    variante
                                    for variante in variantes
                                    if variante['id'] == opcion.identificador
                                ),
                                None,
                            )

                            if variante_seleccionada is None:
                                raise ValueError(
                                    f'No se encontró la variante '
                                    f'{opcion.identificador!r}.'
                                )

                            if variante_seleccionada['categoria'] != opcion.categoria:
                                raise ValueError(
                                    f'La variante {opcion.identificador!r} pertenece a la '
                                    f'categoría {variante_seleccionada["categoria"]!r}, '
                                    f'pero se esperaba {opcion.categoria!r}.'
                                )

                            contenido = variante_seleccionada['contenido']

                        elif opcion.categoria != configuracion_dimension['categoria_original']:
                            raise ValueError(
                                f'La opción de la dimensión {dimension_id!r} no tiene '
                                f'identificador, pero su categoría {opcion.categoria!r} '
                                'no coincide con la categoría original.'
                            )
                    else:
                        contenido = generador.generar(
                            contenido,
                            configuracion_dimension,
                            opcion.categoria,
                        )

                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f'{configuracion.ruta_configuracion}, dimensión '
                        f'{dimension_id!r}, categoría {opcion.categoria!r}: '
                        f'{error}'
                    ) from error

                if (
                    opcion.categoria != configuracion_dimension['categoria_original']
                    or opcion.identificador is not None
                ):
                    es_original = False

            uid = self._uid(
                configuracion.archivo_original,
                evaluacion_dimensiones,
                identificadores_variantes,
            )

            nombre = f'{Path(configuracion.archivo_original).stem}__{uid}.md'

            planes.append(
                PlanVariante(
                    split=split,
                    archivo_original=configuracion.archivo_original,
                    nombre=nombre,
                    contenido=contenido,
                    tipo='original' if es_original else 'sintetico',
                    evaluacion_dimensiones=evaluacion_dimensiones,
                    identificadores_variantes=identificadores_variantes,
                )
            )

        return planes

    """
    def _planificar_variantes(
        self,
        configuracion: ConfiguracionGeneracion,
        split: str,
    ) -> list[PlanVariante]:
        # Crea en memoria todas las variantes de un informe original.

        #Se seleccionan los handlers presentes en la configuración del informe y se
        #calcula el producto cartesiano de sus ``valores_permitidos``. Para cada
        #combinación:

        #1. se parte del Markdown original;
        #2. se aplican los generadores en el orden de los handlers;
        #3. se construye ``evaluacion_dimensiones`` con la categoría final de cada
        #   dimensión;
        #4. se calcula el UID;
        #5. se crea un :class:`PlanVariante` sin escribir todavía en disco.

        #El producto cartesiano es una política provisional. Si el número de
        #dimensiones o categorías aumenta mucho, deberá sustituirse por una estrategia
        #de muestreo o selección configurable.

        #Si después de ignorar dimensiones no queda ningún handler, se planifica una
        #única copia etiquetada como original.
        
        handlers = [
            handler
            for handler in self.dimension_handlers
            if handler.spec.id in configuracion.dimensiones
        ]
        if not handlers:
            return [
                PlanVariante(
                    split=split,
                    archivo_original=configuracion.archivo_original,
                    nombre=(
                        f'{Path(configuracion.archivo_original).stem}__'
                        f'{self._uid(configuracion.archivo_original, {})}.md'
                    ),
                    contenido=configuracion.contenido_original,
                    tipo='original',
                    evaluacion_dimensiones={},
                )
            ]

        # El producto cartesiano permite cubrir ahora todas las combinaciones. Esta
        # política puede sustituirse por una estrategia selectiva si el número de
        # dimensiones hace que el dataset crezca demasiado.
        combinaciones = itertools.product(
            *(handler.spec.valores_permitidos for handler in handlers)
        )
        planes = []
        for categorias in combinaciones:
            contenido = configuracion.contenido_original
            evaluacion_dimensiones = dict(
                (handler.spec.id, categoria)
                for handler, categoria in zip(handlers, categorias)
            )
            es_original = True
            for handler, categoria in zip(handlers, categorias):
                configuracion_dimension = configuracion.dimensiones[handler.spec.id]
                if handler.variant_generator is None:
                    raise RuntimeError(
                        f'La dimensión {handler.spec.id!r} perdió su generador.'
                    )
                try:
                    contenido = handler.variant_generator.generar(
                        contenido,
                        configuracion_dimension,
                        categoria,
                    )
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f'{configuracion.ruta_configuracion}, dimensión '
                        f'{handler.spec.id!r}, categoría {categoria!r}: {error}'
                    ) from error
                if categoria != configuracion_dimension['categoria_original']:
                    es_original = False

            uid = self._uid(
                configuracion.archivo_original,
                evaluacion_dimensiones,
            )
            nombre = f'{Path(configuracion.archivo_original).stem}__{uid}.md'
            planes.append(
                PlanVariante(
                    split=split,
                    archivo_original=configuracion.archivo_original,
                    nombre=nombre,
                    contenido=contenido,
                    tipo='original' if es_original else 'sintetico',
                    evaluacion_dimensiones=evaluacion_dimensiones,
                )
            )
        return planes
    """

    @staticmethod
    def _escribir_planes(
        ruta_dataset: Path,
        planes: list[PlanVariante],
    ) -> dict[str, list[dict[str, Any]]]:
        """Persiste los planes validados y devuelve los tres manifiestos.

        Antes de borrar los Markdown anteriores, comprueba que no hay nombres UID
        duplicados. Después limpia el directorio ``sinteticos``, escribe cada plan y
        agrupa sus registros por split. Por último, crea incluso los manifiestos
        vacíos para mantener siempre el mismo conjunto de archivos de salida.
        """

        nombres = [plan.nombre for plan in planes]
        if len(set(nombres)) != len(nombres):
            raise RuntimeError('Se han producido UIDs de variante duplicados.')

        ruta_sinteticos = ruta_dataset / RUTA_SINTETICOS
        ruta_sinteticos.mkdir(parents=True, exist_ok=True)
        for ruta_obsoleta in ruta_sinteticos.glob('*.md'):
            ruta_obsoleta.unlink()

        manifiestos: dict[str, list[dict[str, Any]]] = {
            split: [] for split in SPLITS
        }
        for plan in planes:

            if plan.contenido is None:
                raise ValueError(
                    f"Plan sin contenido. "
                    f"Documento: {plan.nombre} | "
                    f"Split: {plan.split}"
                )

            (ruta_sinteticos / plan.nombre).write_text(
                plan.contenido + ('' if plan.contenido.endswith('\n') else '\n'),
                encoding='utf-8',
            )
            manifiestos[plan.split].append(plan.como_registro())

        for split in SPLITS:
            ruta_manifiesto = ruta_dataset / f'{split}.json'
            ruta_manifiesto.write_text(
                json.dumps(manifiestos[split], ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
        return manifiestos

    def comprobar_configuraciones(
        self,
        ruta_configuraciones: Path,
        ruta_originales: Path,
        ignorar_dimensiones_sin_handler: bool = False,
    ) -> None:
        """Muestra qué cubre y mezcla cada informe y lanza sus conflictos.

        No escribe ningún archivo.
        """

        configuraciones = self._cargar_configuraciones(
            ruta_configuraciones.resolve(),
            ruta_originales.resolve(),
            ignorar_dimensiones_sin_handler,
        )
        for configuracion in configuraciones:
            permitidas = self._combinaciones_permitidas(configuracion)
            logger.info(
                'Informe',
                informe=configuracion.archivo_original,
                dimensiones=list(configuracion.dimensiones),
                mezclas=sorted({
                    ' + '.join(combinacion.alteradas)
                    for combinacion in permitidas
                    if len(combinacion.alteradas) == 2
                }),
                variantes=len(permitidas),
            )
        self._comprobar_conflictos(configuraciones)

    def generar_variaciones_sinteticas(
        self,
        ruta_configuraciones: Path,
        ruta_originales: Path,
        ruta_dataset: Path,
        train: int | float,
        validation: int | float,
        test: int | float,
        ignorar_dimensiones_sin_handler: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Ejecuta de extremo a extremo la generación sintética.

        Parámetros:
            ruta_configuraciones: carpeta con un JSON por informe original.
            ruta_originales: carpeta que contiene los Markdown de referencia.
            ruta_dataset: destino de ``sinteticos`` y de los manifiestos.
            train: cantidad o proporción de entrenamiento.
            validation: cantidad o proporción de validación.
            test: cantidad o proporción de test.
            ignorar_dimensiones_sin_handler: si es cierto, descarta dimensiones
                configuradas que no pueden gestionarse. Si es falso, lanza un error.

        La función carga y valida todos los originales, calcula el reparto, planifica
        las combinaciones elegidas y únicamente entonces escribe. Devuelve los mismos
        contenidos que quedaron serializados en los tres manifiestos.
        """

        ruta_configuraciones = ruta_configuraciones.resolve()
        ruta_originales = ruta_originales.resolve()
        ruta_dataset = ruta_dataset.resolve()
        configuraciones = self._cargar_configuraciones(
            ruta_configuraciones,
            ruta_originales,
            ignorar_dimensiones_sin_handler,
        )
        cantidades = self._cantidades_por_split(
            len(configuraciones),
            train,
            validation,
            test,
        )
        asignaciones = self._split_por_configuracion(configuraciones, cantidades)

        self._comprobar_conflictos(configuraciones)
        combinaciones = self._seleccionar_por_split(configuraciones, asignaciones)

        planes = []
        for configuracion in configuraciones:
            planes.extend(
                self._planificar_variantes(
                    configuracion,
                    asignaciones[configuracion.ruta_configuracion],
                    combinaciones[configuracion.archivo_original],
                )
            )

        ruta_dataset.mkdir(parents=True, exist_ok=True)
        return self._escribir_planes(ruta_dataset, planes)
