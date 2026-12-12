# Datos, CLI y ejemplos

## Formato de entrada

El programa recibe dos JSON:

1. **Definición de funciones** (`--functions_definition`)
2. **Prompts** (`--input`)

### 1) Definición de funciones

Lista de objetos con:

- `fn_name`: nombre de la función
- `args`: lista de argumentos (`name`, `type`, opcional `enum`)
- `return`: tipo de retorno (se valida, aunque no se usa para generar la llamada)

Ejemplo:

```json
[
  {
    "fn_name": "fn_add_numbers",
    "args": [
      { "name": "a", "type": "number" },
      { "name": "b", "type": "number" }
    ],
    "return": { "type": "number" }
  }
]
```

### 2) Prompts

Lista de objetos con:

- `prompt`: texto en lenguaje natural

Ejemplo:

```json
[
  { "prompt": "What is the sum of 20 and 22?" }
]
```

## Formato de salida

Se genera un JSON con una lista de resultados (mismo orden que los prompts):

```json
[
  {
    "prompt": "What is the sum of 20 and 22?",
    "name": "fn_add_numbers",
    "parameters": { "a": 20, "b": 22 },
    "result": 42
  }
]
```

Campos:
- `prompt`: prompt original
- `name`: función elegida
- `parameters`: argumentos generados
- `result`: resultado calculado al ejecutar la function call (si aplica)

## CLI (argumentos)

Argumentos principales (`src/cli.py`):

- `--functions_definition` (default: `data/input/functions_definition.json`)
- `--input` (default: `data/input/function_calling_tests.json`)
- `--output` (default: `data/output/function_calls.json`)
- `--model` (default: `Qwen/Qwen3-0.6B`)
- `--models` (lista separada por comas; sobreescribe `--model`)
- `--parallel` (ejecuta varios modelos en hilos paralelos)
- `--sequential` (fuerza ejecución secuencial)
- `--gui` (levanta dashboard web)
- `--port` (puerto del dashboard)
- `--visualize` / `-v`
- `--verbose` (implica visualize)

## Ejecución recomendada (Docker)

```bash
make install
make run
```

`make run` ya incluye:
- GUI en `http://localhost:8000`
- apertura automática del navegador (`open_dashboard.sh`)

## Ejemplos incluidos

### Prompts

- `data/input/function_calling_tests.json` (default)
- `data/input/function_calling_tests_basic.json`
- `data/input/function_calling_tests_math.json`
- `data/input/function_calling_tests_strings.json`
- `data/input/function_calling_tests_regex.json`
- `data/input/function_calling_tests_extended.json`
- `data/input/function_calling_tests_hard.json` (casos extensos/difíciles)

### Definiciones

- `data/input/functions_definition.json` (default)
- `data/input/functions_definition_math.json`
- `data/input/functions_definition_text.json`
- `data/input/functions_definition_extended.json`
- `data/input/functions_definition_hard.json` (set amplio de funciones/tipos)

## Comandos rápidos

```bash
make run-basic
make run-math
make run-strings
make run-regex
make run-extended
```

Ejemplo manual:

```bash
make run ARGS="--input data/input/function_calling_tests_math.json --functions_definition data/input/functions_definition_math.json"
```

## Multi-modelo (secuencial o paralelo)

Permite ejecutar la misma batería de prompts con varios modelos.

- Por defecto, si pasas varios modelos, se ejecutan en **paralelo** (un hilo por modelo).
- Puedes forzar secuencial con `--sequential`.

```bash
make run-models MODELS="Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B-Instruct"
```

o:

```bash
make run ARGS="--input data/input/function_calling_tests_basic.json --models Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B-Instruct"
```

### Salidas en modo multi-modelo

Cuando hay más de un modelo:

- un archivo por modelo:
  - `data/output/function_calls__<modelo>.json`
- un resumen comparativo:
  - `data/output/model_comparison.json` (incluye comparación por prompt: `same_name` / `same_parameters`)

Ejemplo de resumen (estructura):

```json
[
  {
    "model": "Qwen/Qwen3-0.6B",
    "output": "data/output/function_calls__Qwen_Qwen3-0.6B.json",
    "prompts": 5,
    "elapsed_seconds": 12.34,
    "status": "ok"
  }
]
```

## Flujo de datos (visual)

```text
functions_definition.json ----+
                               |      +-------------------+      +----------------------+
                               +----> | loader + pydantic | ---> | engine constrained   |
                               |      +-------------------+      | decoding             |
function_calling_tests.json ---+                                  +----------+-----------+
                                                                             |
                                                                             v
                                                                  function_calls.json
                                                                             |
                                                                             +--> (si multi-modelo)
                                                                                  comparison + por-modelo
```
