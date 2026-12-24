# Arquitectura multidimensional

## Objetivo

Esta arquitectura permite que el proyecto genere datos sintéticos, construya prompts y
evalúe más de una dimensión sobre cada informe pericial sin dispersar condicionales por
el cargador, el generador, el evaluador, las métricas y el entrenador.

El código actual ya implementa la primera parte: el registro de dimensiones, la
validación de su configuración y la generación sintética multidimensional. Los bloques
de prompt y evaluación descritos más adelante representan la dirección de evolución;
todavía no forman parte de `DimensionHandler`.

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
  +-- crea producto cartesiano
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

En esta primera fase se compone de un contrato, un validador y un generador sintético
opcional. La evaluación se añadirá en otra fase.

```python
@dataclass(frozen=True)
class DimensionSpec:
    id: str
    valores_permitidos: tuple[str, ...]


@dataclass
class DimensionHandler:
    spec: DimensionSpec
    config_validator: ConfigValidator
    variant_generator: SinteticGenerator | None = None
```

### Responsabilidad de `DimensionSpec`

El contrato común debe contener:

- `id`: identificador usado en los JSON, por ejemplo `conclusion`;
- `valores_permitidos`: categorías admitidas y orden de combinación.

La clave de salida y los criterios del prompt pueden añadirse al contrato cuando se
refactorice la evaluación.

### Capacidades de un `DimensionHandler`

- `config_validator`: valida exclusivamente el bloque de configuración de su
  dimensión.
- `variant_generator`: propone los cambios sintéticos que debe recibir el informe. Es
  opcional.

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
`ids` es `None`, descubre y crea todas las dimensiones en orden lexicográfico.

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

La configuración global contiene el original y un bloque por dimensión:

```json
{
  "archivo_original": "informe.md",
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

No existe todavía una validación transversal de solapamientos entre dimensiones.

### Manifiesto

Un registro de dataset conserva la información general y todas las etiquetas activas:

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

El UID es un hash estable del resumen de `archivo_original` y
`evaluacion_dimensiones`. El nombre es `nombre_original__UID.md`. El formato exacto no
introduce claves adicionales en cada registro.

Se escriben `entrenamiento.json`, `validacion.json` y `test.json`. El split se decide
sobre los archivos originales: todas las variantes de un original permanecen juntas.

### Caso de entrenamiento o evaluación

```python
case = {
    "id": "sinteticos/informe__fechas_incorrectas.md",
    "source": "informe.md",
    "markdown": "...",
    "kind": "synthetic",
    "dimensions": {
        "conclusion": "correcto",
        "fechas": "incorrecto",
    },
    "output": {
        "conclusion": "correcto",
        "fechas": "incorrecto",
    },
}
```

`dimensions` usa identificadores internos. `output` usa las claves del contrato
expuestas al modelo. Es importante no confundir ambos espacios.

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

### `GeneradorManager`

Es el coordinador del flujo de generación. Recibe `list[DimensionHandler]`, rechaza ids
duplicados y mantiene `handlers_por_id`. Sus fases son:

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
8. Calcular el producto cartesiano de categorías.
9. Aplicar secuencialmente los generadores sobre una copia lógica del original.
10. Crear `PlanVariante` con contenido, categoría final, split y UID.
11. Comprobar colisiones de UID.
12. Escribir los Markdown y los tres manifiestos.

`ConfiguracionGeneracion` guarda el JSON validado, el original, sus dimensiones y su
contenido leído. `PlanVariante` es el resultado en memoria pendiente de persistencia.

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
- `_planificar_variantes`: calcula el producto cartesiano y genera planes sin escribir.
- `_escribir_planes`: limpia sintéticos anteriores, escribe variantes y manifiestos.
- `generar_variaciones_sinteticas`: método público que conecta las fases anteriores.

Actualmente, un generador recibe el texto del estado anterior y devuelve el texto
modificado. No existe todavía un objeto `ProposedChange` ni detección global de rangos
solapados. El orden de aplicación es el orden de los handlers recibidos por el manager,
por lo que una futura dimensión debe considerar sus interacciones con cambios
anteriores.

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

La política de combinaciones debe ser configurable:

- una dimensión modificada por variante;
- subconjuntos seleccionados;
- producto cartesiano completo.

**Decisión provisional de esta fase:** se usa producto cartesiano para cubrir todas
las combinaciones de categorías. El crecimiento puede ser exponencial; en el futuro
debe poder sustituirse por una estrategia de muestreo o selección configurable.

## Componentes previstos para prompt y evaluación

Esta parte describe la dirección futura. `DimensionHandler` todavía no recibe
validadores de salida, prompt ni evaluador.

### `PromptManager`

Responsabilidades:

1. Obtener las dimensiones activas.
2. Incorporar los criterios de cada dimensión.
3. Generar el esquema de salida esperado a partir de los contratos.
4. Pedir al modelo únicamente claves y valores admitidos.
5. Aplicar una validación coherente entre entrenamiento e inferencia.

El constructor actual de prompts puede convertirse en este manager o delegar en él.
La clave, ejemplo y categorías no deben seguir escritos manualmente en una sola
plantilla cuando también existen en el código.

La plantilla general puede contener placeholders como:

```text
{criterios_dimensiones}
{formato_salida}
{informe_pericial}
```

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

### `MetricsManager`

Calcula resultados por dimensión, no una única métrica global:

- total de casos aplicables;
- predicciones válidas;
- aciertos;
- precisión o recall cuando tengan sentido;
- matriz de confusión usando las categorías propias de la dimensión;
- errores de formato separados de predicciones incorrectas.

Puede calcular un resumen agregado posterior, pero sin mezclar categorías incompatibles
entre dimensiones.

### Evaluación conjunta y evaluación separada

La arquitectura debe soportar ambos modos.

### Modo conjunto

Una llamada al modelo devuelve todas las dimensiones:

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
- categorías originales permitidas.

Un módulo no debe aceptar ni rechazar dimensiones ajenas.

Como evolución futura, la validación global deberá comprobar claves de salida
duplicadas, coherencia de las dimensiones activas y solapamientos entre cambios.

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
`RuntimeError`. Como evolución futura, pueden introducirse excepciones de dominio:

```text
UnknownDimensionError
DimensionConfigurationError
VariantConflictError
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
  -> producto cartesiano de categorías
  -> generación secuencial por handler
  -> creación de UID y PlanVariante
  -> escritura de Markdown
  -> entrenamiento.json / validacion.json / test.json
```

El script [generar.py](src/ajuste_fino_informes_periciales/generar.py) permite
seleccionar dimensiones con `--dimension`; si no se indica ninguna, la factory crea
todas las dimensiones decoradas. `train.py` reutiliza el mismo manager cuando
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
- producto cartesiano de categorías;
- splits sobre originales;
- UID determinista y tres manifiestos;
- cargador sin responsabilidad de regeneración.

### Próximos pasos

Las siguientes etapas siguen pendientes:

1. decidir el contrato de prompt y evaluación que formará parte de
   `DimensionHandler`;
2. sustituir las constantes globales de `CargadorInformes`;
3. parametrizar prompt, parseo y salida esperada por dimensiones;
4. parametrizar métricas y matrices por dimensión;
5. evaluar si el producto cartesiano debe sustituirse por selección o muestreo;
6. introducir detección de conflictos si los generadores empiezan a modificar rangos
   solapados.

## Pasos para añadir una dimensión al flujo actual

El flujo actual cubre **validación y generación**. Una dimensión nueva debe realizar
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
    return DimensionHandler(
        spec=DimensionSpec(
            id=FECHAS_DIMENSION_ID,
            valores_permitidos=FECHAS_VALUES,
        ),
        config_validator=FechasConfigValidator(),
        variant_generator=FechasSinteticGenerator(),
    )
```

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
generará todas sus combinaciones.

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
- producto cartesiano;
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

datos/
  cargador.py
  generador_manager.py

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
5. sus variantes pueden combinarse con las demás dimensiones;
6. puede registrarse sin modificar `GeneradorManager`;
7. los manifiestos contienen sus categorías bajo `evaluacion_dimensiones`.

El punto 6 es la prueba práctica de que la extensión se está realizando mediante el
registro y no mediante una nueva cadena de condicionales.
