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
- `PROMPTS_DIR`, `PROMPTS_FILE`, `PROMPT_KEY`: ubicación y selección de la plantilla YAML.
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

El flujo realiza, según `.env`:

1. Regenera o reutiliza los datos sintéticos.
2. Carga entrenamiento y test.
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

## Formato que siguen los JSON de entrenamiento y test
A continuación procedemos a explicar los distintos parametros que si o si deben de tener los json que almacenan los datos de entrenamiento, validacion o test. 

Las siguientes variables son respecto a un documento en especifico:
- path (str): ruta relativa en la que se encuentra el informe que sirve como dato de entrada
- evaluacion_conclusiones (str): salida que debe predecir el modelo. Marca el estado del documento respecto a las conclusiones
    - correcto: valor que indica que todo esta bien
    - incorrecto: valor que indica que hay algun problema en las conclusiones
    - no se puede determinar: valor que indica que por falta de información no se puede determinar si hay un fallo o no
- evaluacion_fechas (str): salida que debe predecir el modelo. Marca el estado de las fechas en el documento
    - correcto: valor que indica que las fechas son coherentes entre si
    - incorrecto: valor que indica que hay alguna fecha que se aleja de lo discutido
    - no se puede determinar: valor que indica que por ambiguedad en los datos temporales no se puede saber si las fechas son coherentes o no
    - sin fechas: valor que indica que no hay registros temporales en el informe
- evaluacion_indices (str): salida que debe predecir el modelo. Marca si el orden de los indices es coherente en el documento
    - correcto: valor que indica que el orden de los indices tiene sentido.
    - incorrecto: valor que indica que algun indice o cierta información del documento esta adelantada o atrasada, rompiendo la coherencia de este
- evaluacion_tono (str): salida que debe predecir el modelo.---
    - correcto:---
    - incorrecto:---
    - no se puede determinar:---
- evaluacion_antecedentes (str): salida que debe predecir el modelo.---
    - correcto:---
    - incorrecto:---
    - no se puede determinar:---
- tipo (str): indica si el informe de la ruta es original o si por el contrario esta creado por nosotros

## Formato que siguen los JSON de configuración de variaciones
En este punto vamos a establecer los distintos datos que van a tener los json que configuran las distintas variaciones que puede tener un informe para obtener asi una variante sintetica.

- **archivo-original** (str): nombre que tiene el md original al que se le van a aplicar las variaciones
- **conclusion** (conj):
    - *inicio (str)*: frase que se toma como inicio de sección que vaya a cambiarse
    - *fin (str)*: frase que se toma como final de la sección que vaya a cambiarse
    - *categoria_original (str)*: estado en el que se encuentra el documento original
        - correcto
        - incorrecto
        - no se puede determinar
    - *correcta (str)*: texto por el que sustituir la sección para que el documento se considere correcto
    - *incorrecta (str)*: texto por el que sustituir la sección para que el documento se considere incorrecto
    - *indeterminada (str)*: texto por el que sustituir la sección para que el documento no permita determinar el estado
- **fecha** (conj):
    - *inicio (str)*: frase que se toma como inicio de sección que vaya a cambiarse
    - *fin (str)*: frase que se toma como final de la sección que vaya a cambiarse
    - *categoria_original (str)*: estado en el que se encuentra el documento original
        - correcto
        - incorrecto
        - no se puede determinar
        - sin fechas
    - *correcta (str)*: texto por el que sustituir la sección para que el documento se considere correcto
    - *incorrecta (str)*: texto por el que sustituir la sección para que el documento se considere incorrecto
    - *indeterminada (str)*: texto por el que sustituir la sección para que el documento no permita determinar el estado
- **indices** (conj):
    - *inicio_seccion_uno (str)*: frase que se toma como inicio de la primera sección entre las que se intercambian
    - *fin_seccion_uno (str)*: frase que se toma como final de la primera sección entre las que se intercambian
    - *categoria_original (str)*: estado en el que se encuentra el documento original
        - correcto
        - incorrecto
    - *correcta (conj)*: secciones con las que intercambiar las principales para que el documento tenga un orden coherente
        - *inicio_seccion_dos (str)*: frase que se toma como inicio de la segunda sección entre las que se intercambian
        - *fin_seccion_dos (str)*: frase que se toma como final de la segunda sección entre las que se intercambian
    - *incorrecta (conj)*: secciones con las que intercambiar las principales para que el documento tenga un orden incoherente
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

