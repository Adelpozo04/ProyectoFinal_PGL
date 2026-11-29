# Ajuste fino de informes periciales

Proyecto Python para evaluar la coherencia de conclusiones en informes periciales y entrenar un adaptador LoRA/QLoRA con un modelo de Hugging Face.

## Requisitos

- Python 3.10, 3.11 o 3.12.
- CPU o GPU CUDA.
- Para QLoRA, `bitsandbytes` y una GPU compatible con CUDA.
- Espacio suficiente para el modelo y la caché de Hugging Face.

## Instalación

Desde la raíz del proyecto, crea o activa un entorno virtual y ejecuta:

```bash
python -m pip install --upgrade pip
pip install -e .
```

Para instalar también las herramientas de desarrollo y cobertura:

```bash
pip install -e ".[dev]"
```

La instalación registra el comando `train-lora`.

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
- `EVALUATE_BASE`, `TRAIN_LORA`, `EVALUATE_LORA`: controlan cada fase.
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
