# Dashboard (GUI)

La GUI sirve para ver qué hace el modelo y cómo lo controla el motor en tiempo real. Está pensada para que la entienda también alguien sin base de machine learning: además del estado en vivo, incluye una explicación en lenguaje llano de qué se está filtrando y por qué.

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

La página es un único archivo autocontenido (`src/dashboard.html`, sin dependencias externas: ni fuentes, ni imágenes, ni librerías remotas).

## Estilo y paleta

- Paleta cálida **ámbar/coral sobre grafito marrón** por defecto.
- Tema **paper** alternativo (crema cálida) con el interruptor de tema de la cabecera.
- Código de color consistente en toda la página para los tokens:

| Color | Significado |
|---|---|
| Verde menta ✓ | Token **válido**: pieza permitida como siguiente paso |
| Rojo rayado ✕ | Token **inválido/bloqueado**: pieza tapada por la máscara porque rompería el formato |

La barra de máscara en vivo, los chips del ejemplo y los tokens elegidos usan siempre esta misma leyenda.

## Arquitectura de la GUI (simple)

```text
+-------------------+      eventos       +-------------------+      HTTP/JSON      +------------------+
| engine.py         | -----------------> | dashboard.py      | ------------------> | dashboard.html   |
| (genera tokens)   |                    | (estado + server) | <------------------ | (poll /state)    |
+-------------------+                    +-------------------+    cada 500ms       +------------------+
```

- La página hace polling de `GET /state` cada **500 ms**.
- En ejecuciones multi-modelo, pulsar un modelo envía `POST /select` para ver su detalle en el pipeline principal.
- El interruptor de tema alterna entre la paleta grafito y el tema paper.

## Qué muestra la pantalla

### 1. Hero y diagrama de flujo

Un resumen en lenguaje llano —el modelo escribe la orden pieza a pieza, pone nota a las piezas posibles y una máscara-plantilla tapa las que romperían el formato— y un diagrama animado del flujo completo:

```text
Schema -> Prompt -> Logits -> Máscara -> Salida
```

### 2. «Explícamelo fácil: ¿qué se está filtrando?»

La sección explicativa para no expertos:

- Leyenda grande **válido ✓ / inválido ✕** con el código de color de arriba.
- Tres tarjetas con analogías: qué es un **token** (una pieza de texto), qué son los **logits** (las puntuaciones de cada posible siguiente pieza) y qué hace la **máscara** (tapar las opciones que romperían el JSON/schema).
- Ejemplo paso a paso de `fn_add_numbers` con `a = 2`, `b = 3`: en cada hueco (nombre de la función, parámetro `a`, parámetro `b`, cierre) se muestran los chips permitidos en verde frente a los bloqueados en rojo rayado tachado.
- **Glosario** breve: token, logits, máscara, schema/Pydantic, JSON y constrained decoding.

### 3. Panel superior (estado)

- estado (`Generando`, `Completado`, etc.)
- modelo activo
- progreso (`hechos / total`, con barra de progreso)
- tokens generados

### 4. Pipeline de constrained decoding en vivo

Es la parte más importante para entender el proyecto.

```text
[Paso 1] Prompt + contexto
      -> [Paso 2] El modelo propone logits
      -> [Paso 3] La máscara filtra inválidos
      -> [Paso 4] Se elige token válido y se construye salida
```

Además muestra:
- barra de **válidos vs bloqueados** (verde menta frente a rojo rayado)
- conteos (`X válidos`, `Y bloqueados`, `de N`)
- leyenda por tipo de token elegido

### 5. Estado actual de la generación

- prompt actual
- qué se está generando (nombre / número / string / bool)
- función elegida
- resultado ejecutado (respuesta calculada)
- últimos tokens elegidos

### 6. JSON actual + regla aplicada

- preview del último objeto generado (con `result` visible en la UI)
- regla aplicada en ese momento (por qué se filtran tokens)

### 7. Tabla de resultados

Por cada prompt:
- prompt
- función
- parámetros
- resultado (respuesta)

## Cómo leer la máscara (interpretación rápida)

```text
Total tokens del vocabulario: 1000
Bloqueados por gramática/schema: 965  (rojo rayado ✕)
Válidos: 35                           (verde menta ✓)

=> El modelo no puede "salirse" del formato aunque quiera.
```

## Vista multi-modelo (paralelo)

Cuando se ejecutan varios modelos en paralelo:
- el dashboard muestra un panel **"Modelos en paralelo"** con tarjetas por modelo (estado, progreso, tokens, último resultado)
- puedes pulsar un modelo para ver su detalle en el pipeline principal (`POST /select`)
- cada hilo de modelo emite eventos con su nombre y el estado se consolida de forma thread-safe

## Nota sobre "resultado/respuesta"

El subject pide devolver la **function call** (JSON con `name` y `parameters`).
La GUI además calcula el resultado de esa llamada (por ejemplo `20 + 22 = 42`) para que se vea la respuesta final de forma visual.

Eso se hace en `src/executor.py` y **no cambia** el formato del JSON de salida guardado por el engine.
