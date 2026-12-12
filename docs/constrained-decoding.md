# Constrained Decoding (núcleo)

Este es el componente principal del proyecto. La idea es simple: **el modelo propone, la gramática decide**.

## 1) Qué se restringe y qué no

```text
+---------------------------------------------------------------+
| JSON / Estructura / Schema  (determinístico, motor)          |
|---------------------------------------------------------------|
| {  }  [  ]  :  ,  "  "nombre_param"  nombres de función      |
+---------------------------------------------------------------+

+---------------------------------------------------------------+
| Valores semánticos (elige el modelo, pero con máscara)        |
|---------------------------------------------------------------|
| números, strings, booleans                                    |
+---------------------------------------------------------------+
```

El motor escribe la estructura. El modelo solo elige contenido donde tiene sentido.

## 2) Bucle de generación (vertical)

```text
Prompt del usuario
        |
        v
+---------------------------+
| Construir contexto        |
| (funciones + prompt)      |
+-------------+-------------+
              |
              v
+---------------------------+
| Pedir logits al modelo    |
| get_logits()              |
+-------------+-------------+
              |
              v
+---------------------------+
| Calcular tokens válidos   |
| (JSON + schema + estado)  |
+-------------+-------------+
              |
              v
+---------------------------+
| Aplicar máscara           |
| inválidos = -inf          |
+-------------+-------------+
              |
              v
+---------------------------+
| Elegir mejor token válido |
| (argmax)                  |
+-------------+-------------+
              |
              v
+---------------------------+
| Decodificar token         |
| y actualizar estado       |
+-------------+-------------+
              |
              +------ ¿terminó JSON/campo? ------+
              | sí                               | no
              v                                  |
      +---------------+                          |
      | Guardar valor |                          |
      +-------+-------+                          |
              |                                  |
              +----------------------------------+
                         (repetir)
```

## 3) Qué mira la máscara (horizontal)

```text
Estado actual + tipo esperado + schema
        |              |             |
        +--------------+-------------+
                       |
                       v
          +-------------------------+
          |   ¿Este token es válido |
          |   en este punto?        |
          +------------+------------+
                       |
        +--------------+--------------+
        | sí                          | no
        v                             v
+---------------+            +----------------+
| Se mantiene   |            | Se bloquea     |
| (candidato)   |            | (mask = -inf)  |
+---------------+            +----------------+
```

## 4) Generación de un objeto (paso a paso)

Para cada prompt, el engine construye:

```json
{"prompt":"...","name":"...","parameters":{...}}
```

### Paso A — Nombre de función

- El motor ya fijó `{"prompt": ..., "name": "`.
- Se filtran tokens que no continúen un nombre válido.
- El modelo elige entre prefijos/nombres posibles (`fn_...`).
- Se cierra con comillas y se pasa a `parameters`.

```text
Nombres disponibles: fn_greet, fn_add_numbers, ...
Token candidato "fn_add"  -> válido
Token candidato "hello"   -> inválido (no es función del schema)
```

### Paso B — Claves de parámetros

- Las keys no se "adivinan": se escriben según el schema de la función elegida.
- Esto evita keys inventadas o faltantes.

### Paso C — Valores de parámetros

Depende del tipo del schema:

- `number`: solo tokens que mantienen un número JSON válido (signo, dígitos, punto, exponente en estados válidos).
- `boolean`: solo continuación válida de `true` o `false`.
- `string`: contenido de string JSON válido (con escapes), hasta comilla de cierre.

### Paso D — Cierre y validación

- El motor cierra llaves/comas cuando corresponde.
- Se parsea el JSON generado.
- Se valida contra Pydantic (`FunctionCallOutput`).

## 5) Ejemplo concreto (número)

Prompt: `"What is the sum of 20 and 22?"`

```text
Contexto generado por el motor:
{"prompt":"What is the sum of 20 and 22?","name":"fn_add_numbers","parameters":{"a":

Modelo propone tokens (ejemplo conceptual):
  "20"   -> válido
  "20.0" -> válido
  "tw"   -> inválido (rompe número JSON)
  "},"   -> inválido (valor incompleto)

Máscara:
  válidos: 20, 20.0, 2, ...
  bloqueados: tw, "},", letras, ...

Elección:
  "20"

Luego el motor escribe ",""b":" y repite para b.
```

## 6) Tokenizador BPE local (bonus)

El proyecto implementa `src/bpe_tokenizer.py` para no depender de `slm.encode()/slm.decode()`.

### Qué hace

- Carga `vocab.json` y `merges.txt` (rutas dadas por el SDK).
- Implementa:
  - `encode(text) -> list[int]`
  - `decode(token_ids) -> str`
- Maneja espacios con marcador GPT-2 (`Ġ`) y bytes especiales.

### Uso en el engine

```text
SDK (rutas/modelo) ----------------------+
                                         |
                                         v
                              +----------------------+
                              |    BPETokenizer      |
                              |  encode() / decode() |
                              +----------+-----------+
                                         |
                                         v
                              +----------------------+
                              | ConstrainedEngine    |
                              | usa tokenizer local  |
                              +----------------------+
```

## 7) Fallbacks y robustez

El engine incluye defensas prácticas:

- normalización de prefijos de espacio (`Ġ`, `▁`) al comparar tokens,
- validación JSON incremental para strings/números/bools,
- fallback de selección por nombre de función si el modelo no converge,
- reparación/fallback del objeto final si hace falta (manteniendo formato válido).

La prioridad del subject se respeta: **la validez estructural la garantiza el motor**.
