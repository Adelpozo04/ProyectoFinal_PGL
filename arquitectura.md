# Arquitectura multidimensional

## Objetivo

Esta arquitectura permite que el proyecto genere datos sintéticos, construya prompts y
evalúe más de una dimensión sobre cada informe pericial sin dispersar condicionales por
el cargador, el generador, el evaluador, las métricas y el entrenador.

El código actual implementa el registro de dimensiones, la validación de su
configuración, la generación sintética multidimensional, la construcción de prompts y
las métricas por dimensión. Los evaluadores especializados descritos más adelante
representan la dirección de evolución.

Una dimensión es una propiedad evaluable e independientemente configurable, como:

- coherencia de las conclusiones;
- coherencia de fechas;
- orden de las secciones o índices;
- adecuación del tono;
- coherencia de los antecedentes.

La arquitectura organiza el comportamiento por dimensión, pero conserva en los
managers las decisiones globales que afectan a varias dimensiones.

## Principios

1. Cada dimensión es la fuente única de sus categorías, clave de salida, criterio de
   evaluación y reglas propias.
2. La ausencia de una capacidad debe ser explícita. Una dimensión sin generación
   sintética no implementa métodos vacíos ni simulados.
3. Los managers coordinan; los componentes de cada dimensión implementan reglas
   específicas.
4. Los componentes comunes no conocen nombres concretos de dimensiones ni claves
   derivadas.
5. La validación local de una dimensión y la validación global de una ejecución son
   responsabilidades diferentes.
6. La generación se planifica antes de modificar archivos.
7. Las métricas se conservan y muestran por dimensión.
8. El formato del manifiesto y de la salida del modelo debe permitir activar uno o
   varios módulos registrados.
9. La combinación de dimensiones respeta una prioridad explícita: primero los cambios
   de contenido delimitado, después las sustituciones más locales y al final los
   cambios estructurales del documento.

## Visión general

```text
DimensionFactory
  |
  +-- create_conclusiones
        +-- DimensionSpec
        +-- ConclusionConfigValidator
        +-- ConclusionSinteticGenerator

GeneradorManager
  +-- recibe list[DimensionHandler]
  +-- valida configuraciones
  +-- reparte originales entre splits
  +-- comprueba conflictos entre cambios
  +-- selecciona combinaciones (CombinationsConfig)
  +-- escribe Markdown y manifiestos

CargadorInformes
  +-- carga entrenamiento.json
  +-- carga validacion.json
  +-- carga test.json
```

La factory crea los handlers; no ejecuta generación. `GeneradorManager` conserva un
índice interno por identificador y coordina el flujo. `CargadorInformes` se mantiene
separado y solo lee los manifiestos ya generados.

## Modelo conceptual de una dimensión

Se compone de un contrato, un validador, un generador sintético opcional y un
constructor de prompt opcional.

```python
@dataclass(frozen=True)
class DimensionSpec:
    id: str
    valores_permitidos: tuple[str, ...]
    prioridad: int = 100


@dataclass
class DimensionHandler:
    spec: DimensionSpec
    config_validator: ConfigValidator
    variant_generator: SinteticGenerator | None = None
    prompt_constructor: PromptConstructor | None = None
```

### Responsabilidad de `DimensionSpec`

El contrato común debe contener:

- `id`: identificador usado en los JSON, por ejemplo `conclusion`;
- `valores_permitidos`: categorías admitidas y orden de combinación.
- `prioridad`: orden de ejecución entre dimensiones; un valor menor se aplica antes
  y los empates se resuelven por `id`.

| Prioridad | Dimensión | Motivo |
|---|---|---|
| 10 | `conclusion` | Sustituye un bloque completo y comprueba su texto original |
| 20 | `fechas` | Sustituye varios bloques delimitados |
| 30 | `antecedentes` | Sustituye un fragmento entre dos anclas |
| 40 | `registro_linguistico` | Sustituye un fragmento localizado |
| 50 | `indices` | Mueve apartados completos, ya modificados |

La clave de salida y los criterios del prompt pueden añadirse al contrato cuando se
refactorice la evaluación.

### Capacidades de un `DimensionHandler`

- `config_validator`: valida exclusivamente el bloque de configuración de su
  dimensión.
- `variant_generator`: propone los cambios sintéticos que debe recibir el informe. Es
  opcional.
- `prompt_constructor`: carga el YAML con el objetivo, los criterios y las instrucciones
  de la dimensión.

Un módulo puede contener estas implementaciones directamente o delegarlas a clases
especializadas. No existe la obligación de crear una clase distinta para cada
capacidad si una dimensión es pequeña.

## Factory y registro de dimensiones

`DimensionFactory` centraliza la creación. Cada dimensión tiene exactamente un
identificador y un constructor decorado con él. No se admiten aliases: configuración,
factory, manifiestos y código deben utilizar la misma cadena. Esto evita que una
dimensión aparezca bajo varios nombres y que las reglas de búsqueda oculten errores de
configuración.

`@dimension_builder(id)` añade al método su identificador. La factory inspecciona esos
decoradores y construye el catálogo disponible. `CreateDimension(id)` crea una
dimensión por identificador exacto y comprueba que el handler producido devuelve ese
mismo `DimensionSpec.id`. `CreateDimensions(ids)` conserva el orden solicitado; si
`ids` es `None`, descubre y crea todas las dimensiones en orden lexicográfico. Ese
orden no afecta a la generación: `GeneradorManager` las reordena por `prioridad`.

El catálogo debe rechazar identificadores duplicados. Añadir una dimensión solo
requiere crear su módulo y un método decorado, sin mantener otra lista paralela de
dimensiones disponibles.

```python
handlers = DimensionFactory().CreateDimensions(['conclusion'])
manager = GeneradorManager(handlers)
```

En esta fase, el manager mantiene el registro interno de handlers. La colección debe
rechazar:

- identificadores de dimensión duplicados;
- handlers incompletos;
- solicitudes para dimensiones no registradas.

La selección de dimensiones debe venir de la configuración de la ejecución o estar
definida en un perfil explícito. El orden debe ser estable y no depender de la
implementación accidental de un diccionario.

## Dimensiones simples y complejas

### Dimensión simple

Una dimensión categórica sencilla puede reutilizar casi todos los componentes
genéricos:

```python
module = DimensionHandler(
    spec=DimensionSpec(
        id="fechas",
        valores_permitidos=(
            "correcto",
            "incorrecto",
            "no se puede determinar",
            "sin fechas",
        ),
    ),
    config_validator=FechasConfigValidator(),
)
```

No define un `variant_generator`, por lo que el sistema sabe explícitamente que no
genera variantes. El manager puede ignorarlo o lanzar un error según el parámetro
`ignorar_dimensiones_sin_handler`.

### Dimensión compleja

Una dimensión puede aportar implementaciones especializadas cuando sus reglas no son
compatibles con los componentes genéricos:

```python
module = DimensionHandler(
    spec=index_order_spec,
    config_validator=IndexOrderConfigValidator(),
    variant_generator=SectionSwapGenerator(),
)
```

Si una de estas piezas crece, se divide internamente. Por ejemplo, el generador de
índices podría separar la localización de secciones y la estrategia de intercambio.
Esta separación no obliga a las dimensiones simples a tener clases adicionales.

## Contratos de datos

### Configuración de variaciones

La configuración de un informe contiene el original, un bloque por dimensión y,
opcionalmente, sus límites de mezcla en `combinations`:

```json
{
  "archivo_original": "informe.md",
  "combinations": {
    "mixing": "groups",
    "groups": [["conclusion", "fechas"]]
  },
  "dimensiones": {
    "conclusion": {
      "inicio": "## Conclusiones",
      "fin": null,
      "categoria_original": "correcto",
      "correcto": "",
      "incorrecto": "...",
      "no se puede determinar": "..."
    },
    "fechas": {
      "categoria_original": "correcto",
      "...": "campos específicos de fechas"
    }
  }
}
```

El nombre de cada categoría y el nombre del campo que contiene su variante deben ser
idénticos. No se usan traducciones internas como `incorrecta` para la categoría
`incorrecto`. La configuración JSON es, por tanto, el lugar donde se materializa la
correspondencia entre categorías y textos, mientras que `DimensionSpec` declara las
categorías que la dimensión acepta. Los manifiestos conservan exactamente esos valores.

Este contrato se aplica a todas las dimensiones:

```json
{
  "categoria_original": "incorrecto",
  "correcto": "texto correcto",
  "incorrecto": "",
  "no se puede determinar": "texto indeterminado"
}
```

`GeneradorManager` valida que existen `archivo_original` y `dimensiones`, comprueba
que el original existe y envía a cada validador únicamente su bloque
`dimensiones[id]`. `categoria_original` es obligatoria y pertenece a los valores
permitidos del handler.

La validación implementada distingue:

- estructura global inválida;
- dimensión desconocida;
- campo requerido ausente;
- valor permitido inválido;
- referencia a un tramo inexistente cuando lo valida el generador correspondiente.

Las dimensiones que el informe no define no se modifican. Los conflictos entre
dimensiones se comprueban después, aplicando los cambios (véase
[Detección de conflictos](#detección-de-conflictos)).

### Manifiesto

Un registro de dataset conserva la información general y las etiquetas de las
dimensiones que configura su informe:

```json
{
  "path": "sinteticos/informe__a1b2c3d4e5f67890.md",
  "tipo": "sintetico",
  "evaluacion_dimensiones": {
    "conclusion": "correcto",
    "fechas": "incorrecto"
  }
}
```

El UID es un hash estable del resumen de `archivo_original`, `evaluacion_dimensiones` e
`identificadores_variantes`. El nombre es `nombre_original__UID.md`. Si se aplicó una
variante identificada, el registro añade `identificadores_variantes`.

Las dimensiones ausentes no se completan con ningún valor. `PromptManager.para()`
construye el prompt y el contrato JSON solo con las del caso, y `Metricas` mide cada
dimensión únicamente en los casos que la etiquetan.

Se escriben `entrenamiento.json`, `validacion.json` y `test.json`. El split se decide
sobre los archivos originales: todas las variantes de un original permanecen juntas.

### Caso de entrenamiento o evaluación

```python
caso = {
    'informe': 'informe__a1b2c3d4e5f67890.md',
    'path': 'sinteticos/informe__a1b2c3d4e5f67890.md',
    'tipo': 'sintetico',
    'markdown': '...',
    'salida': {
        'conclusion': 'correcto',
        'fechas': 'incorrecto',
    },
}
```

`salida` contiene solo las dimensiones etiquetadas en el manifiesto, en el mismo orden que
el prompt. Sus claves determinan qué se pide al modelo y qué se mide.

## Componentes de generación actuales

### Organización de la dimensión de conclusiones

La dimensión se separa en tres responsabilidades:

- `conclusiones_data.py`: define el identificador, las categorías y los campos del
  contrato.
- `conclusiones_config_validator.py`: valida la semántica específica de la
  configuración.
- `conclusiones_generator.py`: localiza y sustituye el bloque de conclusiones.

El `ConfigValidator` base solo valida la estructura mínima: objeto JSON, campos
obligatorios y campos permitidos. `ConclusionConfigValidator` es necesario porque
añade reglas que no pertenecen a todas las dimensiones: categorías permitidas,
delimitadores válidos, presencia de las variantes alternativas, normalización de
líneas y condiciones de no vacío. Esas reglas no deben pasar al validador base ni al
manager.

`ConclusionSinteticGenerator` no escribe ficheros. Localiza el último marcador de
inicio, busca su cierre posterior, comprueba opcionalmente que `original` coincide y
devuelve una cadena nueva con el texto correspondiente a la categoría solicitada.
Para la categoría original devuelve el documento intacto. El manager es quien crea
combinaciones y persiste archivos.

### `CargadorInformes`

El cargador es un componente de lectura. No recibe configuraciones de variaciones ni
invoca al generador. `cargar_entrenamiento_validacion()` verifica y carga
`entrenamiento.json` y `validacion.json` para el desarrollo y medición de modelos.
`cargar_todo()` conserva la posibilidad explícita de cargar también `test.json`, pero
el pipeline de entrenamiento no lo utiliza, dejando ese conjunto como holdout final.
La generación se ejecuta independientemente mediante `generar.py` o mediante el
coordinador del pipeline que corresponda.

Acepta registros con un subconjunto de las dimensiones activas. Rechaza dimensiones
desconocidas, categorías no permitidas y registros sin ninguna dimensión.

### `GeneradorManager`

Es el coordinador del flujo de generación. Recibe `list[DimensionHandler]` y,
opcionalmente, un `CombinationsConfig`; sin él permite todas las mezclas y no aplica
límites. Rechaza ids duplicados y grupos con dimensiones no registradas, y ordena los
handlers por prioridad. Sus fases son:

1. Resolver y leer las rutas proporcionadas.
2. Leer todos los JSON de `configuraciones_variaciones_sinteticas`.
3. Validar el contenedor global y la existencia del original.
4. Para cada dimensión configurada:
   - buscar el handler por id exacto;
   - delegar el bloque al `ConfigValidator`;
   - comprobar `categoria_original`;
   - comprobar que existe `variant_generator`.
5. Convertir cada original validado en `ConfiguracionGeneracion`.
6. Calcular cuántos originales pertenecen a entrenamiento, validación y test.
7. Asignar el split a nivel de configuración, antes de generar variantes.
8. Comprobar los conflictos de todos los informes.
9. Enumerar las combinaciones permitidas y seleccionar las de cada split.
10. Aplicar secuencialmente los generadores sobre una copia lógica del original.
11. Crear `PlanVariante` con contenido, categoría final, split y UID.
12. Comprobar colisiones de UID.
13. Escribir los Markdown y los tres manifiestos.

`ConfiguracionGeneracion` guarda el JSON validado, el original, sus dimensiones y su
contenido leído, además de sus límites de mezcla. `PlanVariante` es el resultado en memoria pendiente de persistencia.

Los métodos principales tienen estas responsabilidades:

- `_validar_configuracion_global`: comprueba solo `archivo_original` y `dimensiones`.
- `_validar_archivo_original`: valida nombre `.md`, evita rutas y comprueba existencia.
- `_validar_dimensiones`: localiza handlers, valida bloques y aplica la política de
  dimensiones no manejadas.
- `_cargar_configuraciones`: lee todos los JSON, detecta duplicados y construye objetos
  `ConfiguracionGeneracion`.
- `_cantidades_por_split`: admite enteros que suman el total o proporciones float que
  suman uno.
- `_split_por_configuracion`: asigna cada original a un único split.
- `_uid`: genera el hash determinista del original y de las categorías finales.
- `_validar_mezclas`: valida el bloque `combinations` opcional de un informe.
- `_combinaciones_permitidas`: enumera las combinaciones que admiten a la vez la política
  global y la del informe.
- `_comprobar_conflictos` y `_problemas_informe`: prueban los cambios en memoria y
  reúnen todos los problemas.
- `_seleccionar_por_split`: aplica el máximo y el mínimo por cambio de cada split.
- `_avisar_ausentes_en_entrenamiento`: avisa de categorías que solo existen en informes
  de otros splits.
- `_planificar_variantes`: genera los planes de las combinaciones elegidas sin escribir.
- `_escribir_planes`: limpia sintéticos anteriores, escribe variantes y manifiestos.
- `generar_variaciones_sinteticas`: método público que conecta las fases anteriores.
- `comprobar_configuraciones`: método público que muestra las dimensiones y mezclas de
  cada informe y comprueba sus conflictos sin escribir.

Actualmente, un generador recibe el texto del estado anterior y devuelve el texto
modificado. No existe todavía un objeto `ProposedChange` ni detección global de rangos
solapados. El orden de aplicación lo fija `DimensionSpec.prioridad`, por lo que una
futura dimensión debe considerar sus interacciones con cambios anteriores.

La siguiente estructura es una posible evolución si se necesita detectar conflictos
antes de aplicar modificaciones:

```python
@dataclass(frozen=True)
class ProposedChange:
    dimension_id: str
    category: str
    start: int
    end: int
    replacement: str
    dependencies: tuple[str, ...] = ()
```

El intervalo pertenece al documento original. Esto permite comprobar colisiones antes
de aplicar cambios:

- cambios disjuntos: combinables;
- cambios solapados: rechazados o resueltos por una regla declarada;
- dependencia ordenada: aplicada solo si la dimensión anterior ha finalizado y el
  sistema puede justificar cómo cambian las posiciones.

### Selección de combinaciones

La política de combinaciones se configura con `CombinationsConfig`:

- `none`: una dimensión modificada por variante;
- `groups`: subconjuntos seleccionados;
- `all`: producto cartesiano completo, valor por defecto.

Una variante con una sola dimensión alterada se permite siempre. Cada informe puede
restringir la política global con un bloque `combinations` (`MixingConfig`) en su JSON,
pero no ampliarla: una mezcla debe cumplir ambas.

`seleccionar_combinaciones` actúa solo si las permitidas superan el máximo del split, y lo
hace antes de generar texto:

1. cubre `min_per_change` apariciones de cada cambio, o todas las disponibles si hay menos;
2. completa el cupo con el informe menos usado y, dentro de él, la combinación con las
   categorías menos repetidas.

Un cambio es una categoría de una dimensión o, si la dimensión ofrece variantes con `id`,
cada una de ellas en su informe. `seed` resuelve los empates, por lo que la selección es
reproducible. Si el mínimo no cabe en el máximo, la generación falla.

### Detección de conflictos

Antes de seleccionar, `_comprobar_conflictos` aplica en memoria a cada informe:

1. ningún cambio, para confirmar que la configuración coincide con el original;
2. cada cambio por separado;
3. cada pareja permitida por la política.

Es un conflicto que un cambio no se pueda aplicar o que el resultado de una pareja sea igual
al de uno solo de sus cambios. `ConflictosConfiguracionError` reúne los problemas de todos los
informes y no se escribe nada. Las parejas no permitidas no se prueban, por lo que limitar
`groups` en el informe resuelve la incompatibilidad.

No se detectan los conflictos de significado ni los que solo aparecen al mezclar tres o más
dimensiones, salvo que esa combinación se genere.

### Limitaciones conocidas

- El reparto entre splits sigue el orden de nombre de los informes y no está estratificado
  por dimensión.
- `min_per_change` se aplica a cada variante con `id`. Una dimensión con muchas variantes
  `incorrecto` queda desequilibrada frente a `correcto`, también con un máximo.
- El último encabezado declarado en `indices` abarca hasta el final del documento. Si faltan
  apartados posteriores, se mueven con él.
- Si el original no termina en salto de línea, al mover su último bloque el encabezado
  siguiente queda unido al texto anterior.

## Componentes de prompt y evaluación

`PromptManager`, `FormatoSalida` y `Metricas` ya están implementados. `EvaluationManager` y
los evaluadores especializados describen la dirección futura.

### `PromptManager`

Responsabilidades:

1. Obtener las dimensiones activas.
2. Incorporar los criterios de cada dimensión.
3. Generar el esquema de salida esperado a partir de los contratos.
4. Pedir al modelo únicamente claves y valores admitidos.
5. Aplicar una validación coherente entre entrenamiento e inferencia.

`PromptManager.para(dimension_ids)` devuelve un manager limitado a las dimensiones de un
informe. Su prompt y su contrato JSON solo mencionan esas dimensiones. Lo usan
`EntrenadorLoRA`, `EvaluadorModelo` y `PromptTokensStats` con las claves de `caso['salida']`.

La plantilla común utiliza estos placeholders:

```text
{dimensiones_activas}
{instrucciones_dimensiones}
{directrices_dimensiones}
{formato_salida_dimensiones}
{informe_pericial}
```

### Límite de tokens

El límite es el menor valor entre `model.prompt_tokens_desired` y lo que cabe en memoria. Por
defecto, `EntrenadorLoRA` recorta el centro de los informes que lo superan; la evaluación no
recorta. Con `fail_on_token_limit`, `train.py` comprueba los casos que va a usar antes de
evaluar y entrenar, y lanza `LimiteTokensError` con todos los informes afectados.

### Reproducibilidad

`train.py` llama a `activar_determinismo` antes de cargar el modelo y a `fijar_semilla` con
`model_seed` antes de crear `EntrenadorLoRA` y de cada evaluación. Así, cada etapa es
independiente de las anteriores. La semilla de `CombinationsConfig` solo afecta a la
selección de variantes.

### `EvaluationManager`

El manager separa tres responsabilidades:

```text
texto del modelo
  -> parseo global del JSON
  -> parseo específico de cada dimensión
  -> evaluación específica de cada dimensión
  -> resultado agregado
```

Responsabilidades:

1. Ejecutar la inferencia mediante `EvaluadorModelo`.
2. Validar que la respuesta sea JSON.
3. Delegar cada campo al parser de su dimensión.
4. Comparar la predicción normalizada con la etiqueta esperada.
5. Conservar errores por dimensión sin perder la respuesta original.
6. Devolver un resultado agregado.

El método especializado del evaluador podría tener este contrato:

```python
class DimensionEvaluator(Protocol):
    def evaluate(
        self,
        predicted: object,
        expected: object,
    ) -> DimensionEvaluationResult:
        ...
```

Una implementación genérica devuelve coincidencia exacta:

```python
DimensionEvaluationResult(
    valid=True,
    correct=predicted == expected,
    predicted=predicted,
    expected=expected,
)
```

Una implementación especializada puede calcular puntuación, normalizar estructuras,
extraer subrespuestas o registrar más errores.

### `Metricas`

Calcula resultados por dimensión, no una única métrica global:

- total de casos aplicables;
- predicciones válidas;
- aciertos;
- precisión o recall cuando tengan sentido;
- matriz de confusión usando las categorías propias de la dimensión;
- errores de formato separados de predicciones incorrectas.

Cada dimensión se mide solo en los casos que la etiquetan. Una respuesta es válida si
contiene exactamente las dimensiones del caso. Las dimensiones sin casos se muestran como
"sin casos" y no generan matriz.

Puede calcular un resumen agregado posterior, pero sin mezclar categorías incompatibles
entre dimensiones.

### Evaluación conjunta y evaluación separada

La arquitectura debe soportar ambos modos.

### Modo conjunto

Es el modo implementado. Una llamada al modelo devuelve todas las dimensiones que cubre
el informe:

```json
{
  "conclusion": "correcto",
  "fechas": "incorrecto",
  "indices": "correcto"
}
```

Ventajas:

- una inferencia por informe;
- menos duplicación de entrenamiento;
- coincide con la serialización actual de `caso["salida"]`.

Riesgos:

- un JSON inválido puede afectar a toda la respuesta;
- el prompt y la salida pueden aumentar de tamaño;
- una dimensión compleja puede perjudicar la estabilidad de las demás.

### Modo por dimensión

Cada llamada evalúa una sola dimensión y el prompt solicita únicamente su clave.

Ventajas:

- prompts más pequeños y específicos;
- errores aislados;
- mayor facilidad para dimensiones con criterios muy distintos.

Riesgos:

- más inferencias;
- casos y métricas repetidos;
- mayor coste temporal.

Recomendación inicial: mantener soportados ambos modos, implementar primero el modo
conjunto si el tamaño del prompt lo permite y comprobar su calidad frente al modo por
dimensión.

## Resultado de evaluación

El formato debe conservar información suficiente para depuración:

```json
{
  "id": "sinteticos/informe.md",
  "raw_text": "{...}",
  "json_error": null,
  "dimensions": {
    "conclusion": {
      "expected": "correcto",
      "predicted": "correcto",
      "valid": true,
      "correct": true,
      "error": null
    },
    "fechas": {
      "expected": "correcto",
      "predicted": "incorrecto",
      "valid": true,
      "correct": false,
      "error": null
    }
  }
}
```

Si falla solo una dimensión, debe marcarse esa dimensión como inválida sin descartar
obligatoriamente el resto.

## Reglas de validación

### Validación local

Ya existe para cada módulo de generación:

- campos permitidos de su bloque;
- categorías;
- formato de delimitadores;
- existencia de variantes necesarias;

### Validación global

La implementación actual realiza en `GeneradorManager`:

- nombres de archivos originales;
- dimensión registrada y con generador;
- configuración duplicada para un informe;
- categorías originales permitidas;
- grupos de `combinations` con dimensiones configuradas en el informe;
- conflictos entre cambios de distintas dimensiones.

Un módulo no debe aceptar ni rechazar dimensiones ajenas.

Como evolución futura, la validación global deberá avisar de las dimensiones omitidas por
no tener handler, los campos desconocidos y los cambios que no alteran el texto.

## Manejo de errores

Los errores deben ser explícitos y contener contexto:

- dimensión;
- archivo de configuración o manifiesto;
- número de entrada cuando corresponda;
- campo afectado;
- motivo concreto.

No deben utilizarse valores por defecto silenciosos ni implementaciones vacías para
capacidades no soportadas.

Actualmente se usan principalmente `ValueError`, `TypeError`, `FileNotFoundError` y
`RuntimeError`, además de dos excepciones de dominio que heredan de `ValueError`:

- `ConflictosConfiguracionError`: cambios o mezclas que no se pueden aplicar;
- `LimiteTokensError`: casos que superan el límite de tokens.

Como evolución futura, pueden introducirse otras:

```text
UnknownDimensionError
DimensionConfigurationError
InvalidModelOutputError
ManifestValidationError
```

## Flujo actual de generación

```text
generar.py
  -> DimensionFactory.CreateDimensions()
  -> GeneradorManager
  -> lectura de JSON de configuración
  -> validación global
  -> validación por dimensión
  -> lectura del original
  -> reparto de originales entre splits
  -> comprobación de conflictos
  -> selección de combinaciones según CombinationsConfig
  -> generación secuencial por handler
  -> creación de UID y PlanVariante
  -> escritura de Markdown
  -> entrenamiento.json / validacion.json / test.json
```

El script [generar.py](src/ajuste_fino_informes_periciales/generar.py) permite
seleccionar dimensiones con `--dimension`; si no se indica ninguna, la factory crea
todas las dimensiones decoradas. Lee la política del bloque `combinations` de la
configuración predeterminada o de `--config-file`, y con `--solo-comprobar` valida sin
escribir. `train.py` reutiliza el mismo manager cuando
`regenerate_synthetic_data` está activado. `CargadorInformes` se usa después y no
regenera datos.

Todo el plan se calcula antes de `_escribir_planes`. Un error de lectura, validación o
generación impide llegar a la limpieza y escritura de los datos sintéticos.

## Flujo futuro completo

```text
1. Registrar dimensiones
2. Seleccionar dimensiones activas
3. Cargar y validar configuraciones
4. Planificar variantes
5. Detectar incompatibilidades
6. Aplicar cambios y escribir variantes
7. Escribir manifiestos tipados
8. Cargar casos y construir salida esperada
9. Construir prompts desde los contratos
10. Entrenar o ejecutar inferencia
11. Parsear y evaluar cada dimensión
12. Mostrar métricas por dimensión
```

El sistema no debe escribir variantes o manifiestos parciales antes de saber que el
plan y todas las configuraciones son válidos.

## Estrategia de migración incremental

### Estado aplicado

Ya están implementados:

- `DimensionSpec`, `DimensionHandler`, `ConfigValidator` y `SinteticGenerator`;
- `DimensionFactory` con descubrimiento por decoradores;
- validación y generación específica de conclusiones;
- `GeneradorManager`;
- política de mezclas, máximo por split y mínimo por cambio;
- splits sobre originales;
- UID determinista y tres manifiestos;
- cargador sin responsabilidad de regeneración;
- límites de mezcla por informe y detección de conflictos;
- prompt, salida esperada, métricas y matrices limitadas a las dimensiones de cada
  informe;
- límite de tokens estricto opcional.

### Próximos pasos

Las siguientes etapas siguen pendientes:

1. estratificar el reparto entre splits por dimensión;
2. compensar el mínimo de `correcto` en dimensiones con muchas variantes identificadas;
3. corregir las limitaciones conocidas de `IndicesSinteticGenerator`;
4. avisar de dimensiones omitidas, campos desconocidos y cambios sin efecto;
5. permitir evaluadores especializados por dimensión.

## Pasos para añadir una dimensión al flujo actual

El flujo actual cubre validación, generación, prompt y métricas. Una dimensión nueva debe realizar
los siguientes pasos:

### 1. Elegir un único identificador

Definir un id estable, por ejemplo `fechas`. Se utilizará sin aliases en:

- factory;
- `DimensionSpec.id`;
- bloque bajo `dimensiones` en los JSON;
- `evaluacion_dimensiones` de los manifiestos.

### 2. Definir los datos del contrato

Crear un módulo de datos, por ejemplo `fechas_data.py`, con:

- identificador;
- tupla ordenada de categorías;
- campos base obligatorios;
- campos permitidos.

Los nombres de los campos que contienen variantes deben coincidir exactamente con los
valores de categoría.

### 3. Implementar el validador

Crear una subclase de `ConfigValidator`, por ejemplo `FechasConfigValidator`. Debe:

1. declarar campos obligatorios y permitidos;
2. llamar a `super().validar(datos)`;
3. normalizar datos si es necesario;
4. validar los tipos y categorías propias;
5. comprobar que existen las variantes necesarias;
6. devolver una copia lista para usar.

La validación específica no debe aceptar ni interpretar bloques de otras dimensiones.

### 4. Implementar el generador sintético

Crear una subclase de `SinteticGenerator`. Su método `generar` recibe:

- el texto actual de la variante;
- solo la configuración validada de esa dimensión;
- la categoría que debe producir.

Debe devolver una cadena modificada sin escribir archivos. Si la categoría es la
original, puede devolver el texto recibido. Si modifica rangos, debe validar
delimitadores o parámetros suficientes para no aplicar el cambio sobre contenido
inesperado.

### 5. Registrar la dimensión en `DimensionFactory`

Importar sus componentes y añadir un método decorado:

```python
@dimension_builder(FECHAS_DIMENSION_ID)
def create_fechas(self) -> DimensionHandler:
    spec = DimensionSpec(
        id=FECHAS_DIMENSION_ID,
        valores_permitidos=FECHAS_VALUES,
        prioridad=20,
    )
    return DimensionHandler(
        spec=spec,
        config_validator=FechasConfigValidator(),
        variant_generator=FechasSinteticGenerator(),
        prompt_constructor=PromptConstructor(
            settings.prompts_dir / 'fechas_prompt.yaml',
            spec,
        ),
    )
```

La prioridad debe ser menor que la de `indices` si la dimensión modifica texto de los
apartados. El YAML del prompt es obligatorio para entrenar y evaluar.

La factory y `DimensionSpec.id` deben coincidir exactamente. No es necesario editar
`GeneradorManager`.

### 6. Añadir configuración a los originales

Incorporar el bloque bajo `dimensiones` con `categoria_original` y un campo por
categoría:

```json
{
  "archivo_original": "informe.md",
  "dimensiones": {
    "fechas": {
      "categoria_original": "correcto",
      "correcto": "...",
      "incorrecto": "...",
      "no se puede determinar": "..."
    }
  }
}
```

Cada original puede contener varias dimensiones. En ese caso, `GeneradorManager`
generará las combinaciones que permita `CombinationsConfig`. Para usar la dimensión en
mezclas con `mixing: "groups"`, hay que añadirla a los grupos de `config.json`; si no, se
altera siempre sola. Si choca con otra en un informe, se limita en el `combinations` de
ese informe.

### 7. Añadir pruebas

Como mínimo probar:

- creación mediante `DimensionFactory`;
- estructura y semántica de configuración válida e inválida;
- categorías y nombres de campo coincidentes;
- variante original sin modificación;
- cada categoría sintética;
- conservación del contenido original;
- combinación con otra dimensión;
- inclusión de sus etiquetas en `evaluacion_dimensiones`;
- ubicación conjunta de todas las variantes de un original en un solo split.

### 8. Ejecutar la generación

Ejecutar:

```bash
python -m ajuste_fino_informes_periciales.generar
```

Comprobar antes que no hay conflictos, sin escribir archivos:

```bash
python -m ajuste_fino_informes_periciales.generar --solo-comprobar --ignorar-dimensiones-sin-handler
```

O limitar la prueba a la dimensión:

```bash
python -m ajuste_fino_informes_periciales.generar --dimension fechas
```

Si el JSON contiene dimensiones no seleccionadas, el comportamiento predeterminado
es lanzar un error. `--ignorar-dimensiones-sin-handler` omite esas dimensiones de la
generación.

## Pruebas recomendadas

Las pruebas actuales de generación cubren o deberían cubrir:

- registro de módulos válidos;
- dimensiones duplicadas;
- dimensión sencilla sin generador;
- validador local con bloques inválidos;
- una dimensión con categorías propias;
- política de mezclas, límites y mínimos por cambio;
- conflictos entre dimensiones;
- reparto sin fuga entre splits;
- UID determinista;
- manifiestos con varias etiquetas;
- compatibilidad temporal del formato anterior.

Las pruebas del futuro flujo de evaluación deberán cubrir además:

- claves de salida duplicadas;
- combinación de cambios disjuntos;
- rechazo de solapamientos;
- salida conjunta correcta;
- fallo de una sola dimensión;
- salida con claves ausentes o desconocidas;
- métricas aisladas por dimensión;

## Estructura de paquetes sugerida

```text
core/
  config_validator.py
  dimension_handler.py
  dimension_spec.py
  sintetic_generator.py

dimensiones/
  conclusiones_data.py
  conclusiones_config_validator.py
  conclusiones_generator.py
  fechas_data.py
  fechas_config_validator.py
  fechas_generator.py

config/
  combinations_config.py
  input_config.py
  settings.py

datos/
  cargador.py
  conflictos_configuracion_error.py
  generador_manager.py
  selector_combinaciones.py

utils/
  formato_salida.py
  limite_tokens_error.py
  prompt_manager.py

dimension_factory.py
generar.py
```

No es obligatorio crear todos estos archivos desde el inicio. Una dimensión sencilla
puede definir varias piezas pequeñas en un único archivo. La estructura se divide
cuando el tamaño, las dependencias o las pruebas dejan de ser cómodos.

## Criterios de aceptación de una dimensión

Una nueva dimensión está lista cuando:

1. tiene un contrato estable;
2. sus categorías y campos de variante usan exactamente los mismos nombres;
3. su configuración puede validarse sin conocer otras dimensiones;
4. su generador no escribe archivos y no conoce los splits;
5. sus variantes pueden combinarse con las demás dimensiones o sus límites están
   declarados en `groups`;
6. puede registrarse sin modificar `GeneradorManager`;
7. los manifiestos contienen sus categorías bajo `evaluacion_dimensiones`.

El punto 6 es la prueba práctica de que la extensión se está realizando mediante el
registro y no mediante una nueva cadena de condicionales.
