# Documentación de Call Me Maybe

Esta carpeta contiene la documentación técnica del proyecto.

## Índice

- [`overview.md`](overview.md) — Qué es el proyecto, problema que resuelve y objetivos.
- [`architecture.md`](architecture.md) — Estructura del código y flujo general.
- [`constrained-decoding.md`](constrained-decoding.md) — Cómo funciona el motor de constrained decoding (núcleo del proyecto).
- [`gui.md`](gui.md) — Dashboard web: paleta ámbar/coral, explicación en lenguaje llano de tokens válidos/inválidos, qué muestra y cómo leerlo.
- [`data-and-cli.md`](data-and-cli.md) — Entradas/salidas, argumentos CLI, ejemplos y modo multi-modelo.
- [`development.md`](development.md) — Docker/Makefile, lint, tests y notas de desarrollo.

## Lectura recomendada

1. `overview.md`
2. `architecture.md`
3. `constrained-decoding.md`
4. `gui.md`

## Resumen rápido

```text
Prompt + definiciones de funciones
              |
              v
   +------------------------+
   |  Carga y validación    |  (JSON + Pydantic)
   +------------------------+
              |
              v
   +------------------------+
   |  Motor constrained     |  (logits + máscara + gramática/schema)
   |  decoding              |
   +------------------------+
              |
              +-----------------------> Dashboard web (visualización)
              |
              v
   +------------------------+
   |  JSON de function call |
   |  (output válido)       |
   +------------------------+
```
