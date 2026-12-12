# Dashboard (GUI)

La GUI sirve para ver qué hace el modelo y cómo lo controla el motor en tiempo real.

## Cómo se inicia

Con Docker (recomendado):

```bash
make run
```

Esto:
- levanta el contenedor con `--gui --port 8000`
- expone `http://localhost:8000`
- ejecuta `open_dashboard.sh` para abrir el navegador en el host

También puedes usar:

```bash
make gui
```

## Arquitectura de la GUI (simple)

```text
+-------------------+      eventos       +-------------------+      HTTP/JSON      +------------------+
| engine.py         | -----------------> | dashboard.py      | ------------------> | dashboard.html   |
| (genera tokens)   |                    | (estado + server) | <------------------ | (poll /state)    |
+-------------------+                    +-------------------+    cada 500ms       +------------------+
```

## Qué muestra la pantalla

### 1. Panel superior (estado)

- estado (`Generando`, `Completado`, etc.)
- modelo activo
- progreso (`hechos / total`)
- tokens generados

### 2. Pipeline de constrained decoding

Es la parte más importante para entender el proyecto.

```text
[Paso 1] Prompt + contexto
      -> [Paso 2] El modelo propone logits
      -> [Paso 3] La máscara filtra inválidos
      -> [Paso 4] Se elige token válido y se construye salida
```

Además muestra:
- barra de **válidos vs bloqueados**
- conteos (`X válidos`, `Y bloqueados`, `de N`)

### 3. Estado actual de la generación

- prompt actual
- qué se está generando (nombre / número / string / bool)
- función elegida
- resultado ejecutado (respuesta calculada)
- últimos tokens elegidos

### 4. JSON actual + regla aplicada

- preview del último objeto generado (con `result` visible en la UI)
- regla aplicada en ese momento (por qué se filtran tokens)

### 5. Tabla de resultados

Por cada prompt:
- prompt
- función
- parámetros
- resultado (respuesta)

## Cómo leer la máscara (interpretación rápida)

```text
Total tokens del vocabulario: 1000
Bloqueados por gramática/schema: 965
Válidos: 35

=> El modelo no puede "salirse" del formato aunque quiera.
```

## Vista multi-modelo (paralelo)

Cuando se ejecutan varios modelos en paralelo:
- el dashboard muestra un panel **"Modelos en paralelo"** con tarjetas por modelo (estado, progreso, tokens, último resultado)
- puedes pulsar un modelo para ver su detalle en el pipeline principal
- cada hilo de modelo emite eventos con su nombre y el estado se consolida de forma thread-safe

## Nota sobre "resultado/respuesta"

El subject pide devolver la **function call** (JSON con `name` y `parameters`).
La GUI además calcula el resultado de esa llamada (por ejemplo `20 + 22 = 42`) para que se vea la respuesta final de forma visual.

Eso se hace en `src/executor.py` y **no cambia** el formato del JSON de salida guardado por el engine.
