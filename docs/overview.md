# Visión general

## ¿De qué trata el proyecto?

**Call Me Maybe** convierte lenguaje natural en **llamadas a funciones estructuradas** (JSON válido).

Ejemplo:

```text
Prompt: "What is the sum of 265 and 345?"
```

Salida esperada (no una respuesta en texto, sino la llamada a herramienta):

```json
{
  "prompt": "What is the sum of 265 and 345?",
  "name": "fn_add_numbers",
  "parameters": { "a": 265, "b": 345 }
}
```

Esto es la base de los sistemas de *function calling / tool use* en LLMs.

## El problema

Un modelo pequeño como `Qwen/Qwen3-0.6B` puede entender la intención, pero falla con frecuencia al generar JSON estricto:

- comas o llaves mal puestas,
- tipos incorrectos (`"265"` en vez de `265`),
- nombres de función inventados,
- parámetros fuera del schema.

Con *prompting* solo no hay garantía estructural.

## La solución de este proyecto

En lugar de "pedirle" al modelo que respete el formato, el programa **obliga** el formato durante la generación:

1. El modelo propone probabilidades (logits) para el siguiente token.
2. El motor calcula qué tokens son válidos según:
   - la gramática JSON,
   - el schema de la función,
   - el estado actual de la generación.
3. Los tokens inválidos se bloquean (máscara).
4. Se elige un token válido.

Resultado: el JSON final es válido por construcción.

## Objetivos cumplidos

- CLI compatible con el subject (`python -m src ...`).
- Validación de inputs con `pydantic`.
- Sin librerías prohibidas para function calling.
- Uso de la API pública de `llm_sdk.Small_LLM_Model`.
- Constrained decoding real (no solo prompt engineering).
- Tokenizador BPE local (bonus) con `encode/decode`.
- Visualización en terminal y dashboard web (bonus).
- Ejecución Dockerizada por Makefile (bonus práctico).
- Soporte multi-modelo y ejemplos extra de entrada.

## Flujo mental (alto nivel)

```text
+---------------------+
| Usuario / Makefile  |
+----------+----------+
           |
           v
+---------------------+      +----------------------+
| CLI + Loader        | ---> | Funciones + Prompts  |
| (args + JSON)       |      | validados (Pydantic) |
+----------+----------+      +----------------------+
           |
           v
+---------------------+
| Small_LLM_Model     |
| (Qwen3-0.6B)        |
+----------+----------+
           |
           v
+--------------------------------------------------+
| Constrained Engine                               |
|                                                  |
|  logits -> mascara -> token valido -> repetir    |
|                                                  |
+---------------------------+----------------------+
                            |
                            v
                 +----------------------+
                 | function_calls.json  |
                 | (JSON válido)        |
                 +----------------------+
```
