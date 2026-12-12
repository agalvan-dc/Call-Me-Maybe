<pre>   ██████╗ █████╗ ██╗     ██╗         ███╗   ███╗███████╗    ███╗   ███╗ █████╗ ██╗   ██╗██████╗ ███████╗
  ██╔════╝██╔══██╗██║     ██║         ████╗ ████║██╔════╝    ████╗ ████║██╔══██╗╚██╗ ██╔╝██╔══██╗██╔════╝
  ██║     ███████║██║     ██║         ██╔████╔██║█████╗      ██╔████╔██║███████║ ╚████╔╝ ██████╔╝█████╗
  ██║     ██╔══██║██║     ██║         ██║╚██╔╝██║██╔══╝      ██║╚██╔╝██║██╔══██║  ╚██╔╝  ██╔══██╗██╔══╝
  ╚██████╗██║  ██║███████╗███████╗    ██║ ╚═╝ ██║███████╗    ██║ ╚═╝ ██║██║  ██║   ██║   ██████╔╝███████╗
   ╚═════╝╚═╝  ╚═╝╚══════╝╚══════╝    ╚═╝     ╚═╝╚══════╝    ╚═╝     ╚═╝╚═╝  ╚═╝   ╚═╝   ╚═════╝ ╚══════╝
</pre>

## Ejecutar

```bash
make run
```

`make run` levanta el contenedor y el dashboard en `http://localhost:8000` (abre el navegador automáticamente con `open_dashboard.sh`).

Ejemplos rápidos:

```bash
make run-math
make run-strings
make run-regex
make run-hard
make run-models MODELS="Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B-Instruct"
```

Pasar argumentos manuales:

```bash
make run ARGS="--input data/input/function_calling_tests_basic.json --functions_definition data/input/functions_definition.json"
```

Ver todas las opciones:

```bash
make help
```

## Paralelismo (multi-modelo)

Cuando pasas varios modelos (`--models`), el proyecto puede ejecutarlos en **hilos paralelos** (un hilo por modelo), guardar un JSON por modelo y generar `data/output/model_comparison.json` con comparación por prompt.

```bash
make run ARGS="--models Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B-Instruct --parallel"
```

## Cómo funciona (resumen)

1. Se cargan y validan los JSON de entrada (`functions_definition` + prompts) con `pydantic`.
2. Se carga el modelo (`Qwen/Qwen3-0.6B` por defecto) con la API pública de `llm_sdk`.
3. Para cada prompt, el engine genera token a token:
   - obtiene logits del modelo,
   - calcula una máscara de tokens válidos (JSON/schema),
   - elige un token válido y repite.
4. Se guarda la salida en `data/output/function_calls.json`.

```text
Prompt + schema
      |
      v
+-------------------+     +---------------------+     +-------------------+
| Modelo (logits)   | --> | Máscara/gramática   | --> | Token válido      |
+-------------------+     +---------------------+     +---------+---------+
                                                                 |
                                         +-----------------------+
                                         |
                                         v
                               JSON válido (function call)
```

## Documentación

La documentación detallada está en [`docs/`](docs/README.md):

- [`docs/overview.md`](docs/overview.md)
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/constrained-decoding.md`](docs/constrained-decoding.md)
- [`docs/gui.md`](docs/gui.md)
- [`docs/data-and-cli.md`](docs/data-and-cli.md)
- [`docs/development.md`](docs/development.md)
- [`docs/improvements.md`](docs/improvements.md) (7 recomendaciones implementadas)

## Notas

- La salida incluye `prompt`, `name`, `parameters` y además `result` (resultado ejecutado de la function call).
- La GUI muestra el mismo resultado en vivo para visualizar la respuesta.
