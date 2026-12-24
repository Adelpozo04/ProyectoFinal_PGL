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
    - X
    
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

