# Arquitectura del proyecto

## Estructura de carpetas

```text
call-me/
├── Makefile                 # Reglas Docker (install/run/lint/test/help/...)
├── open_dashboard.sh        # Abre el navegador cuando el dashboard está listo
├── README.md                # Introducción rápida (root)
├── docs/                    # Documentación detallada
├── data/
│   ├── input/               # JSONs de prompts y definiciones de funciones
│   └── output/              # Resultados generados
├── src/
│   ├── __main__.py          # Orquestación CLI -> carga -> ejecución
│   ├── cli.py               # Parseo de argumentos
│   ├── loader.py            # Lectura/validación de JSON
│   ├── models.py            # Schemas Pydantic
│   ├── engine.py            # Núcleo constrained decoding
│   ├── grammar.py           # Reglas JSON/schema (válidos/inválidos)
│   ├── bpe_tokenizer.py     # Tokenizador BPE local (encode/decode)
│   ├── display.py           # Visualización terminal + eventos
│   ├── dashboard.py         # Servidor HTTP + estado para GUI
│   ├── dashboard.html       # Interfaz web (dashboard, un solo archivo sin dependencias)
│   └── executor.py          # Ejecuta la function call (para mostrar resultado)
├── llm_sdk/                 # SDK provisto por el subject
└── tests/                   # Tests con pytest
```

## Responsabilidades por módulo

| Módulo | Qué hace |
|---|---|
| `src/cli.py` | Define y valida argumentos (`--input`, `--functions_definition`, `--model(s)`, `--gui`, etc.) |
| `src/models.py` | Modelos Pydantic (`FunctionDef`, `PromptDef`) |
| `src/loader.py` | Carga JSON desde disco y valida estructura/tipos |
| `src/engine.py` | Genera la function call token a token con restricciones |
| `src/grammar.py` | Ayuda a decidir si un token/parcial es válido (JSON/num/bool/string) |
| `src/bpe_tokenizer.py` | Implementa BPE local (vocab + merges) para `encode/decode` |
| `src/display.py` | Imprime pasos en terminal y emite eventos a la GUI |
| `src/dashboard.py` | Guarda estado compartido y sirve `/`, `/state` (polling cada 500 ms) y `/select` (multi-modelo) |
| `src/dashboard.html` | Dashboard autocontenido (paleta ámbar/coral sobre grafito, tema paper): explicación en lenguaje llano de tokens válidos ✓ / inválidos ✕ y estado en vivo (pipeline, máscara, tokens, resultados) |
| `src/executor.py` | Calcula un resultado real de la llamada (ej. suma) para visualizar respuesta |
| `src/__main__.py` | Conecta todo: CLI, GUI, modelos, ejecución, resumen |

## Flujo de ejecución (horizontal)

```text
+-----------+    +---------+    +-----------+    +-------------------+    +-------------+
| Make/Docker| ->| __main__| -> |  loader   | -> |  engine (por      | -> | output JSON |
| make run  |    |  CLI    |    | + models  |    |  prompt/modelo)   |    | + summary   |
+-----------+    +----+----+    +-----------+    +---------+---------+    +-------------+
                      |                                     |
                      |                                     v
                      |                           +-------------------+
                      |                           | display/dashboard |
                      |                           | (eventos en vivo) |
                      |                           +-------------------+
                      v
                +-----------+
                | dashboard |
                | server    |
                +-----------+
```

## Paralelismo multi-modelo

Cuando hay varios modelos, `__main__` puede lanzarlos en paralelo:

```text
main
  |
  +--> Thread modelo A --> Small_LLM_Model A --> ConstrainedEngine A --> output_A.json
  |
  +--> Thread modelo B --> Small_LLM_Model B --> ConstrainedEngine B --> output_B.json
  |
  +--> join + comparación --> model_comparison.json
```

Cada hilo usa su propio `Visualizer` y sus eventos incluyen el nombre del modelo.  
`DashboardState` consolida eventos con lock para evitar condiciones de carrera.

## Flujo interno de `__main__` (vertical)

```text
                +----------------------+
                |      make run        |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | Parse args (cli.py)  |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | Cargar funciones y   |
                | prompts (loader)     |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | ¿GUI activa?         |
                +----+------------+----+
                     | sí         | no
                     v            |
          +-------------------+   |
          | Iniciar dashboard |   |
          | + open_dashboard  |   |
          +---------+---------+   |
                    +-------------+
                           |
                           v
                +----------------------+
                | Por cada modelo:     |
                | - cargar SLM         |
                | - crear engine       |
                | - run()              |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | Guardar JSON(s) y    |
                | comparison summary   |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | Mantener GUI viva    |
                | (si aplica)          |
                +----------------------+
```

## Por qué está separado así

- `engine.py` concentra la lógica difícil (decoding restringido).
- `grammar.py` evita mezclar reglas de formato con el bucle de generación.
- `dashboard.py/html` están desacoplados: solo consumen eventos/estado.
- `loader/models` aíslan validación de entrada.
- `__main__` orquesta, pero no implementa el algoritmo.
