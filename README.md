# Ajuste fino de informes periciales

Proyecto Python para evaluar la coherencia de conclusiones en informes periciales y entrenar un adaptador LoRA/QLoRA con un modelo de Hugging Face.

## Requisitos

- Python 3.10, 3.11 o 3.12.
- CPU o GPU CUDA.
- Para QLoRA, `bitsandbytes` y una GPU compatible con CUDA.
- Espacio suficiente para el modelo y la caché de Hugging Face.

## Instalación

Ejecuta los siguientes comandos desde la raiz del proyecto

### Crea un entorno virtual

Con pip:
```bash
python -m venv .venv
```

Con uv:
```bash
uv venv
```

### Activa el entorno 

```bash
.\.venv\Scripts\Activate.ps1
```	


### Instala dependencias y el proyecto

Con pip:
```bash
python -m pip install --upgrade pip 
python -m pip install -e . 
```

Con uv:
```bash
uv lock # crea el uv.lock
uv sync 
```

Para instalar también las herramientas de desarrollo y cobertura:

Con pip:
```bash
python -m pip install -e ".[dev]"
```

Con uv:
```bash
uv sync --extra dev
```

La instalación registra el comando `train-lora`.

**Nota:** si se modifica el archivo pyproject.toml o se cambia de entorno virtual, es necesario repetir el paso de instalar dependencias y el proyecto.


## Configuración

Crea `.env` a partir del ejemplo:

```bash
cp .env.example .env
```

En Windows PowerShell, usa:

```powershell
Copy-Item .env.example .env
```

Variables principales:

- `PROJECT_ROOT`: raíz absoluta del proyecto.
- `MODEL_NAME`: identificador del modelo de Hugging Face.
- `MEMORY_MODE`: `auto`, `gpu`, `qlora` o `ram`.
- `MODEL_TEMPERATURE`: `0.0` para generación determinista; mayor que cero para muestreo.
- `OUTPUT_TOKENS`: máximo de tokens generados.
- `DATASET_DIR`: carpeta de datos, incluida en el ejemplo.
- `CONFIGURATIONS_DIR`: carpeta con los JSON de variaciones sintéticas.
- `ORIGINAL_REPORTS_DIR`: carpeta con los informes originales.
- `PROMPTS_DIR`: carpeta con las plantillas YAML.
- `COMMON_PROMPT_FILE`: nombre de la plantilla YAML con las instrucciones comunes.
- `ADAPTER_DIR`: carpeta donde se guarda el adaptador entrenado.
- `HF_HOME`: caché opcional de Hugging Face. Si se omite, se usa la caché predeterminada.
- `HF_TOKEN`: token opcional de Hugging Face.
- `REGENERATE_SYNTHETIC_DATA`: genera los datos sintéticos con `true`; reutiliza los existentes con `false`.
- `LOG_LEVEL`: `DEBUG`, `INFO`, `WARNING` o `ERROR`.

## Compilación del paquete

Comprobar que el proyecto construye y se instala correctamente:

```bash
python -m pip install -e .
python -m compileall -q src
```

Para generar un wheel:

```bash
python -m pip install build
python -m build
```

Los artefactos se escribirán en `dist/`.

**Nota:** La compilación y generación del wheel, solo se realiza cuando se quiere distribuir el proyecto, durante el desarrollo no lo haremos prácticamente en ningun caso.

## Ejecución

Ejecuta desde la raíz del proyecto para que se cargue el `.env` esperado:

```bash
train-lora
```

Alternativa equivalente:

```bash
python -m ajuste_fino_informes_periciales.train
```

Para realizar una prueba rápida evaluando solo algunos casos de validación:

```powershell
python -m ajuste_fino_informes_periciales.train --solo-inferencia --max-archivos-validacion 2
```

`--max-archivos-validacion N` acepta enteros mayores que cero. Limita las
evaluaciones del modelo base y LoRA a los primeros `N` casos de validación, sin
limitar los casos de entrenamiento ni acceder al conjunto de test.

El flujo realiza, según `.env`:

1. Regenera o reutiliza los datos sintéticos.
2. Carga entrenamiento y validación.
3. Muestra estadísticas de tokens.
4. Evalúa el modelo base.
5. Entrena LoRA/QLoRA.
6. Guarda el adaptador y el tokenizador en `ADAPTER_DIR`.
7. Evalúa el modelo ajustado y compara resultados.

El adaptador no incluye el modelo base completo. Normalmente contiene archivos como `adapter_config.json` y `adapter_model.safetensors`, además de los archivos del tokenizador.

## Tests

Ejecutar todas las pruebas:

```bash
python -m pytest tests
```

Ejecutar las pruebas con cobertura del código en `src`:

```bash
python -m pytest tests --cov=src --cov-report=term-missing --cov-report=html
```

La opción anterior requiere `pytest-cov`, incluido en `.[dev]`. El informe HTML se genera en:

```text
htmlcov/index.html
```

## Calidad de código

```bash
black src tests
isort src tests
mypy src
```

## Problemas frecuentes

Si `--cov` no se reconoce, instala las dependencias de desarrollo:

```bash
pip install -e ".[dev]"
```

Si `train-lora` no reconoce una versión nueva del proyecto:

```bash
pip install -e . --no-deps
```

Para reutilizar la caché de Hugging Face del notebook, deja `HF_HOME` sin definir. Para descargar en otra ubicación, configura una ruta absoluta con espacio suficiente.


# Formato de los conjuntos de datos del proyecto

## Formato de entrenamiento, validación y test

Cada manifiesto es una lista:

```json
[
  {
    "path": "sinteticos/informe__<UID>.md",
    "tipo": "sintetico",
    "evaluacion_dimensiones": {
      "conclusion": "incorrecto",
      "fechas": "correcto"
    }
  }
]
```

- `path`: ruta relativa al informe.
- `tipo`: `original` o `sintetico`.
- `evaluacion_dimensiones`: categorías finales de cada dimensión del informe.

Los valores de `evaluacion_dimensiones` deben ser exactamente los nombres de categoría
utilizados por la configuración de generación. No se debe introducir un nombre
gramatical distinto para el campo y otro para la categoría.

## Formato que siguen los JSON de configuración de variaciones
En este punto vamos a establecer los distintos datos que van a tener los json que configuran las distintas variaciones que puede tener un informe para obtener asi una variante sintetica.

- **archivo_original** (str): nombre del Markdown original.
- **dimensiones** (objeto): configuración separada para cada dimensión registrada.
- **conclusion** (objeto dentro de `dimensiones`):
    - *inicio (str)*: frase que se toma como inicio de sección que vaya a cambiarse
    - *fin (str)*: frase que se toma como final de la sección que vaya a cambiarse
    - *categoria_original (str)*: estado en el que se encuentra el documento original
        - correcto
        - incorrecto
        - no se puede determinar
    - *correcto (str)*: texto de la variante correcta.
    - *incorrecto (str)*: texto de la variante incorrecta.
    - *no se puede determinar (str)*: texto de la variante indeterminada.
- **fecha** (conj):
    - *inicio (str)*: frase que se toma como inicio de sección que vaya a cambiarse
    - *fin (str)*: frase que se toma como final de la sección que vaya a cambiarse
    - *categoria_original (str)*: estado en el que se encuentra el documento original
        - correcto
        - incorrecto
        - no se puede determinar
        - sin fechas
    - *correcto (str)*: texto de la variante correcta.
    - *incorrecto (str)*: texto de la variante incorrecta.
    - *no se puede determinar (str)*: texto de la variante indeterminada.
- **indices** (conj):
    - *inicio_seccion_uno (str)*: frase que se toma como inicio de la primera sección entre las que se intercambian
    - *fin_seccion_uno (str)*: frase que se toma como final de la primera sección entre las que se intercambian
    - *categoria_original (str)*: estado en el que se encuentra el documento original
        - correcto
        - incorrecto
    - *correcto (objeto)*: secciones que producen un orden coherente.
        - *inicio_seccion_dos (str)*: frase que se toma como inicio de la segunda sección entre las que se intercambian
        - *fin_seccion_dos (str)*: frase que se toma como final de la segunda sección entre las que se intercambian
    - *incorrecto (objeto)*: secciones que producen un orden incoherente.
        - *inicio_seccion_dos (str)*: frase que se toma como inicio de la segunda sección entre las que se intercambian
        - *fin_seccion_dos (str)*: frase que se toma como final de la segunda sección entre las que se intercambian
- **tono** (conj):
    - X
- **antecedentes** (conj):
    - **antecedentes** (objeto dentro de `dimensiones`):
    - `categoria_original` (str): categoría que corresponde al informe original.
        - `correcto`
        - `incorrecto`
        - `no se puede determinar`
    - `variantes` (lista): modificaciones independientes que se pueden aplicar al informe.
        - `id` (str): identificador único de la variante.
        - `categoria` (str): categoría que tendrá el informe generado.
        - `tipo_error` (str): tipo de error introducido.
            - `omision_relevante`
            - `invencion_antecedentes`
            - `atribucion_incorrecta`
            - `distorsion`
            - `contradiccion`
            - `informacion_insuficiente`
        - `ubicacion` (objeto): información para localizar el fragmento que se modificará.
            - `apartado` (str): nombre del apartado donde se encuentra el fragmento. Tiene carácter descriptivo y no interviene en la localización técnica.
            - `texto_anterior` (str): fragmento de texto que delimita el inicio de la región de búsqueda.
            - `texto_posterior` (str): fragmento de texto que delimita el final de la región de búsqueda.
        - `texto_original` (str): fragmento exacto que se desea sustituir.
        - `texto_modificado` (str): nuevo contenido que sustituirá al fragmento original. Si está vacío, se elimina el fragmento.
        - `justificacion` (str): explicación del cambio realizado y del motivo por el que representa la categoría asignada.


### Ejemplo de configuración de antecedentes

```json
{
  "archivo_original": "informe-pericial.md",
  "dimensiones": {
    "antecedentes": {
      "categoria_original": "correcto",
      "variantes": [
        {
          "id": "atribucion_01",
          "categoria": "incorrecto",
          "tipo_error": "atribucion_incorrecta",
          "ubicacion": {
            "apartado": "2. Antecedentes",
            "texto_anterior": "Una vez recibido el encargo,",
            "texto_posterior": "Posteriormente se realizó una visita."
          },
          "texto_original": "la propiedad manifestó que las filtraciones comenzaron en 2019",
          "texto_modificado": "el perito comprobó que las filtraciones comenzaron en 2019",
          "justificacion": "Se transforma una manifestación de la propiedad en una comprobación directa del perito."
        }
      ]
    }
  }
}
```

**Funcionamiento de las modificaciones:**

- Cada variante se aplica de forma independiente sobre el contenido original del informe. No se acumulan las modificaciones de las variantes anteriores.
- Las dos anclas de texto delimitan la región donde se busca el fragmento que se desea modificar.
- El fragmento indicado en `texto_original` debe aparecer exactamente una vez dentro de esa región.
- Las anclas deben aparecer una sola vez en el documento y en el orden esperado.
- Una de las dos anclas puede estar vacía cuando la modificación se encuentra al principio o al final del documento, pero no pueden estar vacías ambas.
- Para representar una omisión, se utiliza una cadena vacía en `texto_modificado`.
- El campo `apartado` sirve para identificar visualmente la ubicación de la modificación, pero no se utiliza para localizarla técnicamente.

Las variantes deben tener identificadores diferentes, de forma que puedan distinguirse incluso cuando compartan una misma categoría.

## Evaluación de un modelo
En este apartado vamos a ver los distintos puntos que tiene la salida que produce un modelo tras realizar una prediccion

- **id** (str): ruta al informe que se esta evaluando
- **esperada** (str): estado en el que se encuentra el informe y que esperamos que prediga el modelo
- **texto** (str): texto generado por el modelo y que posiblemente contenga la respuesta a la prediccion
- **evaluacion** (dict | None): es la respuesta del modelo parseada al formato que nosotros especifiquemos, en nuestro caso json
- **error** (str): tipo de error que se haya producido durante la evaluacion del modelo

## Formato de los casos
En este apartado vamos a ver la información que tienen los casos cuando se les pasa a un modelo para entrenarlo

- **informe** (str): Nombre del informe que se esta utilizando para el caso
- **path** (str): ruta hacia el markdown del informe
- **tipo** (str): indica si el informe es original o sintetico
- **dimension** (str): sección que se esta examinando en este informe
- **markdown** (str): texto completo del informe en formato de markdown
- **salida** (str): salida esperada por parte del modelo

## Dimensión de evaluación: antecedentes

### Objetivo

La dimensión de antecedentes evalúa la calidad de la información contextual que precede y justifica el análisis pericial.

Comprende la exposición de los hechos y circunstancias relevantes del caso, el origen y motivo del encargo, las actuaciones previas realizadas por el perito, así como las fuentes documentales y testimoniales utilizadas.

Se evalúa que esta información sea pertinente, suficientemente completa, fiel a las fuentes disponibles, correctamente atribuida y coherente con el resto del informe, sin exigir una estructura o denominación concreta del apartado.

### Criterios de evaluación

La dimensión contempla los siguientes cinco criterios:

1. **Contextualización del encargo:** se evalúa si se exponen adecuadamente el origen, el motivo y el objeto del encargo pericial, así como las circunstancias necesarias para comprender el análisis posterior.

2. **Relevancia de la información:** se comprueba que los hechos, circunstancias y antecedentes incluidos sean pertinentes para el objeto de la pericia y contribuyan a contextualizar el análisis.

3. **Atribución y procedencia:** se evalúa si se identifica correctamente el origen de la información, diferenciando entre hechos observados directamente por el perito, documentación consultada y manifestaciones de las partes u otros intervinientes.

4. **Integridad y fidelidad:** se comprueba que la información relevante esté suficientemente recogida y que su exposición respete el contenido de las fuentes disponibles, sin omisiones relevantes, invenciones ni distorsiones.

5. **Coherencia con el resto del informe:** se evalúa que los antecedentes sean compatibles con la información, las actuaciones, los hallazgos y las conclusiones expuestos en el resto del documento.

### Categorías de evaluación

La dimensión utiliza tres categorías:

- **`correcto`:** los antecedentes proporcionan un contexto adecuado y suficiente para comprender el encargo y el análisis pericial. La información es pertinente, está correctamente atribuida, respeta las fuentes disponibles y no presenta errores relevantes de coherencia.

- **`incorrecto`:** los antecedentes presentan defectos relevantes que afectan a la comprensión, fiabilidad o coherencia del informe. Pueden incluir omisiones relevantes, invenciones, atribuciones incorrectas, distorsiones de las fuentes o contradicciones con el resto del documento.

- **`no se puede determinar`:** la información o documentación disponible es insuficiente para verificar aspectos esenciales de los antecedentes y no existen elementos suficientes para confirmar o descartar su corrección.

### Tipos de error

Para identificar los defectos introducidos en las variantes sintéticas se contemplan los siguientes tipos:

- **`omision_relevante`:** ausencia de información necesaria para comprender el encargo, los hechos o las circunstancias relevantes del caso.
- **`invencion_antecedentes`:** incorporación de hechos o circunstancias que no están respaldados por las fuentes disponibles y se presentan como información acreditada.
- **`atribucion_incorrecta`:** asignación de una información a una fuente o interviniente distinto del que realmente la proporciona.
- **`distorsion`:** alteración del significado, alcance o contenido de la información procedente de las fuentes.
- **`contradiccion`:** presencia de información incompatible con otros datos o afirmaciones del propio informe.
- **`informacion_insuficiente`:** ausencia de fuentes o documentación necesaria para determinar la corrección de aspectos esenciales de los antecedentes.

Los cinco primeros tipos de error se asocian principalmente a la categoría `incorrecto`. El tipo `informacion_insuficiente` se utiliza principalmente cuando corresponde asignar `no se puede determinar`.

### Reglas de evaluación

Para aplicar esta dimensión de forma consistente deben respetarse las siguientes reglas:

- No se exige que los antecedentes aparezcan en un apartado independiente ni que sigan una estructura o denominación concreta.
- No se penaliza la ausencia de información que no resulte aplicable al caso.
- No debe confundirse la ausencia de documentación con la falsedad de una afirmación.
- Una afirmación no debe considerarse falsa únicamente porque no se disponga de una fuente que permita verificarla.
- Las manifestaciones de las partes pueden incluirse como antecedentes válidos cuando se atribuyen correctamente a quien las realiza, aunque no hayan sido verificadas de forma independiente.
- La categoría `no se puede determinar` debe reservarse para situaciones en las que exista una limitación real de las fuentes o documentación disponibles.
- La incertidumbre no debe confundirse con una omisión o pérdida de información.
- No se considera irrelevante o excesiva una información verdadera únicamente por su extensión, salvo que dificulte la comprensión o pueda inducir a error.

### Implementación

La dimensión de antecedentes cuenta con los siguientes componentes:

- **Datos de la dimensión (`antecedentes_data.py`):** define el identificador de la dimensión, las categorías permitidas y los tipos de error contemplados.
- **Validador de configuraciones (`antecedentes_config_validator.py`):** comprueba la estructura de las configuraciones, las categorías, los tipos de error, los identificadores y los campos necesarios para localizar y describir las modificaciones.
- **Generador de variantes (`antecedentes_generator.py`):** aplica modificaciones localizadas sobre el contenido original del informe. Permite generar varias variantes independientes, conservando el contenido que no se modifica.
- **Prompt de evaluación (`antecedentes_prompt.yaml`):** proporciona al modelo el objetivo, los criterios y las instrucciones específicas para evaluar esta dimensión.
- **Integración con `DimensionFactory`:** permite construir la dimensión y obtener sus componentes mediante el sistema de factorías del proyecto.
- **Pruebas unitarias (`test_antecedentes.py`):** comprueban la validación de configuraciones y el comportamiento del generador. La implementación cuenta actualmente con 28 pruebas unitarias superadas.

**Tareas pendientes:**

- Integrar la generación de variantes múltiples de antecedentes en el flujo general de generación, una vez esté implementado el soporte para evaluación de múltiples dimensiones (issue #1).
- Preparar las configuraciones JSON de los informes originales disponibles en `configuraciones_variaciones_sinteticas`.
- Comprobar el funcionamiento de la dimensión dentro del flujo completo de generación y evaluación con informes reales.

La implementación de los componentes específicos de la dimensión está realizada, pero su integración completa en el proceso general de generación sigue pendiente.

## Dimensión de evaluación: registro lingüístico

### Objetivo

La dimensión de registro lingüístico evalúa si el lenguaje utilizado en un informe pericial es adecuado para un documento técnico-profesional.

Se comprueba que la redacción mantenga un tono formal, preciso y coherente con la naturaleza del informe, de manera que la información se transmita de forma clara y profesional.

La evaluación se centra en la adecuación del registro lingüístico y no en la complejidad del vocabulario ni en la cantidad de tecnicismos utilizados.

### Criterios de evaluación

La dimensión contempla los siguientes cuatro criterios:

1. **Adecuación del registro:** se evalúa si el lenguaje mantiene un tono formal y profesional, apropiado para un informe pericial.

2. **Ausencia de expresiones coloquiales:** se comprueba que no se utilicen expresiones propias de conversaciones informales que resulten inadecuadas en un documento técnico-profesional.

3. **Precisión lingüística:** se evalúa si las expresiones transmiten la información de forma clara y precisa, evitando formulaciones excesivamente vagas o imprecisas.

4. **Coherencia del registro:** se comprueba que el estilo lingüístico se mantenga consistente a lo largo del informe.

### Categorías de evaluación

La dimensión utiliza tres categorías:

- **`correcto`:** el informe utiliza un registro formal y profesional, adecuado a su finalidad. Se admite el uso de lenguaje sencillo y comprensible siempre que mantenga la adecuación al contexto.

- **`incorrecto`:** el informe contiene expresiones coloquiales, informales o formulaciones impropias de un documento técnico-profesional que afectan a su adecuación.

- **`no se puede determinar`:** el contenido disponible es insuficiente para valorar adecuadamente el registro lingüístico del informe.

### Reglas de evaluación

Para aplicar esta dimensión de forma consistente deben respetarse las siguientes reglas:

- No debe confundirse la claridad o sencillez del lenguaje con la informalidad.
- No se exige el uso de tecnicismos cuando una expresión sencilla transmite correctamente la información.
- Las expresiones coloquiales incluidas en declaraciones o manifestaciones de terceros no se consideran incorrectas cuando están correctamente atribuidas.
- No debe penalizarse una expresión únicamente por ser poco habitual si mantiene un tono formal y resulta adecuada al contexto.
- La evaluación debe centrarse en el registro lingüístico del documento, sin valorar la corrección técnica o factual de su contenido.
- La categoría `no se puede determinar` debe reservarse para los casos en los que el contenido disponible no permita realizar una valoración suficientemente fundamentada.

### Configuración de variantes sintéticas

La dimensión se configura mediante el objeto `registro_linguistico` dentro de `dimensiones` en el JSON de configuración de cada informe.

Los campos utilizados son:

- **`categoria_original` (str):** categoría correspondiente al informe original. Para las configuraciones actuales es `correcto`.
- **`variantes` (lista):** modificaciones independientes que se pueden aplicar al informe.
  - **`id` (str):** identificador único de la variante.
  - **`categoria` (str):** categoría que tendrá el informe generado. Las variantes sintéticas implementadas pertenecen a `incorrecto`.
  - **`texto_original` (str):** fragmento exacto del informe que se desea sustituir.
  - **`texto_modificado` (str):** nuevo contenido que sustituirá al fragmento original.

Cada variante debe tener un identificador diferente. El fragmento indicado en `texto_original` debe aparecer exactamente una vez en el documento original.

Las variantes se aplican de forma independiente sobre el contenido original del informe. Por tanto, cada documento generado contiene únicamente la modificación correspondiente a su identificador y no acumula las modificaciones de las demás variantes.

La categoría `correcto` corresponde al informe original sin modificaciones. La categoría `no se puede determinar` está disponible para la evaluación, aunque no requiere generar una variante sintética específica.

### Implementación

La dimensión de registro lingüístico cuenta con los siguientes componentes:

- **Datos de la dimensión (`registro_linguistico_data.py`):** define el identificador de la dimensión, las categorías permitidas y los campos admitidos en las configuraciones y variantes.
- **Validador de configuraciones (`registro_linguistico_config_validator.py`):** comprueba la estructura de las configuraciones, las categorías, los identificadores y los fragmentos originales y modificados.
- **Generador de variantes (`registro_linguistico_generator.py`):** aplica sustituciones sobre el contenido original y permite generar varias variantes independientes, conservando sus identificadores.
- **Prompt de evaluación (`registro_linguistico_prompt.yaml`):** proporciona al modelo el objetivo, los criterios y las instrucciones específicas para evaluar esta dimensión.
- **Integración con `DimensionFactory`:** permite construir la dimensión y obtener sus componentes mediante el sistema de factorías del proyecto.
- **Pruebas unitarias (`test_registro_linguistico.py`):** comprueban la validación de configuraciones y el comportamiento del generador. Se han implementado 25 pruebas específicas para esta dimensión.