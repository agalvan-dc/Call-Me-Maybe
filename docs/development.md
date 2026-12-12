# Desarrollo y ejecución (Docker / Makefile)

## Requisitos

- Docker
- `make`
- Navegador (para abrir el dashboard automáticamente)

Opcional (fuera de Docker): Python 3.10+ y `uv`.

## Comandos principales

```bash
make help
```

Muestra todas las opciones disponibles.

### Comandos más usados

```bash
make install      # build imagen Docker
make run          # ejecutar + dashboard
make run-hard     # dataset duro (JSON extenso)
make run-models MODELS="m1,m2"  # multi-modelo paralelo
make test         # pytest en Docker
make lint         # flake8 + mypy en Docker
make clean        # limpiar caches/artefactos
```

## Qué hace `make run`

```text
make run
  |
  +--> mkdir cache HF (host)
  |
  +--> lanza open_dashboard.sh 8000 (background, host)
  |      |
  |      +--> espera a que responda http://localhost:8000
  |           y abre navegador
  |
  +--> docker run (puerto 8000 mapeado)
         |
         +--> python -m src --gui --port 8000 $(ARGS)
```

## Diagrama de entorno (Docker)

```text
+----------------------------- HOST ----------------------------------+
|                                                                     |
|  make run                                                           |
|    |                                                                |
|    +--> open_dashboard.sh -------------------------------------+    |
|    |                                                          |    |
|    +--> docker run -p 8000:8000 ...                           |    |
|                                                               |    |
|   +----------------------- CONTAINER -----------------------+  |    |
|   |  python -m src --gui --port 8000                       |  |    |
|   |     |                                                  |  |    |
|   |     +--> dashboard HTTP server (:8000)  <--------------+--+----+
|   |     +--> constrained engine                            |       |
|   |     +--> lee/escribe /app (volumen del repo)          |       |
|   +--------------------------------------------------------+       |
|                                                                     |
+---------------------------------------------------------------------+
```

## Tests

Se ejecutan dentro de Docker:

```bash
make test
```

Cobertura actual (tests incluidos):
- CLI (`tests/test_cli.py`)
- gramática (`tests/test_grammar.py`)
- loader/validación (`tests/test_loader.py`)
- smoke test del engine con modelo fake (`tests/test_engine_fake.py`)

## Lint

```bash
make lint
make lint-strict
```

## Estructura de salida

- `data/output/function_calls.json` (modo normal)
- `data/output/function_calls__<modelo>.json` (multi-modelo)
- `data/output/model_comparison.json` (multi-modelo)

## Notas de implementación

- El motor usa la API pública de `Small_LLM_Model`.
- El tokenizer BPE local está en `src/bpe_tokenizer.py` y se usa desde el engine.
- La GUI es stdlib (`http.server`) + HTML/JS estático (sin frameworks).
- La respuesta/resultado mostrado en GUI se calcula en `src/executor.py` para visualización.


## Paralelismo

- `--parallel` ejecuta un hilo por modelo (recomendado para comparar modelos).
- `--sequential` fuerza el modo anterior.
- La GUI muestra tarjetas por modelo y permite seleccionar cuál inspeccionar.
- El resumen `model_comparison.json` incluye comparación por prompt.
