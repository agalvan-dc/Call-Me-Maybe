# Mejoras implementadas (7 recomendaciones)

Este documento describe las 7 mejoras aplicadas para reducir errores de selección de función y argumentos en la generación.

> Nota: la validez estructural JSON sigue garantizada por **constrained decoding** (máscaras de tokens + schema). Las heurísticas son una capa de guía/validación, no sustituyen al constraint.

## 1) Reranking híbrido de función (heurística + prior)

**Código:** `src/heuristics.py` (`score_function`, `rank_functions`, `pick_allowed_functions`) y `src/engine.py` (`_allowed_name_set`, `_gen_name`).

- Se calcula un score por función usando señales del prompt (palabras clave, intención, tipos, aridad) y metadatos de la función (nombre, descripción, parámetros).
- Si hay confianza suficiente, se estrecha el conjunto de funciones permitidas para la generación del nombre (`allowed_names`).
- Si el conjunto estrecho falla, el engine relaja a la lista completa (fallback seguro).

**Resultado:** evita casos como elegir `fn_get_square_root` para “Greet Alice”.

## 2) Validación semántica + retries

**Código:** `src/engine.py` (`_validate_call`, `_score_call`, `_generate_call`).

- Cada candidato generado se valida semánticamente:
  - función conocida
  - parámetros requeridos presentes
  - mismatch de intención (cuando la heurística tiene alta confianza)
- Si falla la validación, se reintenta con otra estrategia (top función / set completo).
- Se conserva fallback seguro para no romper la ejecución.

**CLI:** `--max-retries` (default: 2)

## 3) Extracción de candidatos de argumentos desde el prompt

**Código:** `src/heuristics.py` (`extract_signals`, `infer_arg_candidates`) y `src/engine.py` (`_generate_call_once`).

- Se extraen señales del prompt:
  - números (enteros/decimales, evitando tokens tipo `42Student`)
  - strings entre comillas
  - booleanos (`true/false/active/inactive/...`)
- Se infieren argumentos por función/campo (ej. descuento: precio vs porcentaje; repeat: texto y veces; regex: source/pattern/replacement).
- Cuando el candidato es compatible con el schema, se emite como literal JSON válido (slot seguro).

**Resultado:** reduce errores como `text="-"` convertido en `"'-'"` o números mal asignados.

## 4) Few-shots dinámicos por intención

**Código:** `src/engine.py` (`_build_system_prompt`).

- En lugar de ejemplos fijos, se seleccionan ejemplos del catálogo según el ranking de intención del prompt.
- Se incluyen solo ejemplos de funciones disponibles en el set cargado.

**Resultado:** mejor guía para modelos pequeños sin romper el formato.

## 5) Decoding más fuerte por slots (schema + candidatos)

**Código:** `src/engine.py` (`_generate_call_once`, `_emit_literal`, generadores `_gen_*`).

- El valor de cada parámetro se genera según su tipo de schema (string/number/integer/boolean/object/array).
- Si hay un candidato confiable compatible con el slot, se inserta como literal JSON canónico.
- Si no hay candidato, se usa generación token-a-token con máscaras de gramática.

**Resultado:** menos deriva en argumentos y más consistencia de tipos.

## 6) Best-of-N por prompt

**Código:** `src/engine.py` (`_score_call`, `_generate_call`).

- Se pueden generar `N` candidatos por prompt y elegir el mejor por score.
- El score combina:
  - ranking heurístico de función
  - completitud de parámetros
  - coincidencia de números/strings con el prompt
  - ejecutabilidad del resultado (`execute_call`)

**CLI:** `--best-of-n` (default: 1)

## 7) Paralelismo por prompt

**Código:** `src/engine.py` (`run`) y `src/cli.py` (`--prompt-workers`).

- `run()` soporta ejecución con `ThreadPoolExecutor` para procesar prompts en paralelo.
- Se preserva el orden final de resultados.
- Se protege la inferencia del modelo con lock (`_model_lock`) para seguridad.
- Los eventos de visualización se sincronizan (`_viz_lock`).

**CLI:** `--prompt-workers` (default: 1)

**Nota:** con un único modelo en memoria, el speedup real puede ser limitado por el lock de inferencia; la infraestructura queda lista y es útil cuando el backend/modelo permite más concurrencia o para aislar trabajo por workers.

## Flags nuevas (CLI)

- `--max-retries N` (validación semántica + reintentos)
- `--best-of-n N` (selección del mejor candidato)
- `--prompt-workers N` (paralelismo por prompt)
- `--no-heuristics` (desactiva rerank/hints/few-shots dinámicos para comparar)

## Ejemplo

```bash
make run-hard
make run ARGS="--input data/input/function_calling_tests_hard.json --functions_definition data/input/functions_definition_hard.json --best-of-n 2 --max-retries 2 --prompt-workers 2"
```
