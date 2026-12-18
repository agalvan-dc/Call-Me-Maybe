<div align="center">

<pre>
   ██████╗ █████╗ ██╗     ██╗         ███╗   ███╗███████╗    ███╗   ███╗ █████╗ ██╗   ██╗██████╗ ███████╗
  ██╔════╝██╔══██╗██║     ██║         ████╗ ████║██╔════╝    ████╗ ████║██╔══██╗╚██╗ ██╔╝██╔══██╗██╔════╝
  ██║     ███████║██║     ██║         ██╔████╔██║█████╗      ██╔████╔██║███████║ ╚████╔╝ ██████╔╝█████╗
  ██║     ██╔══██║██║     ██║         ██║╚██╔╝██║██╔══╝      ██║╚██╔╝██║██╔══██║  ╚██╔╝  ██╔══██╗██╔══╝
  ╚██████╗██║  ██║███████╗███████╗    ██║ ╚═╝ ██║███████╗    ██║ ╚═╝ ██║██║  ██║   ██║   ██████╔╝███████╗
   ╚═════╝╚═╝  ╚═╝╚══════╝╚══════╝    ╚═╝     ╚═╝╚══════╝    ╚═╝     ╚═╝╚═╝  ╚═╝   ╚═╝   ╚═════╝ ╚══════╝
</pre>

**constrained decoding** · **function calling** · **logits masking** · **JSON schema** · **Pydantic validation** · **small language models**

![Python](https://img.shields.io/badge/language-Python-3776AB?style=flat-square)
![Model](https://img.shields.io/badge/default%20model-Qwen%2FQwen3--0.6B-blueviolet?style=flat-square)
![Validation](https://img.shields.io/badge/validation-Pydantic-e92063?style=flat-square)
![Docker](https://img.shields.io/badge/run-Docker%20%2B%20Make-2496ED?style=flat-square)
![42](https://img.shields.io/badge/42-Call%20Me%20Maybe-000000?style=flat-square)

> Turn natural-language prompts into **valid JSON function calls** from a **small language model** — not by hoping it formats correctly, but by **constraining every generated token**.

</div>

## Table of Contents

- [Description](#description)
- [How It Works](#how-it-works)
- [Usage](#usage)
- [Parallel Multi-Model Runs](#parallel-multi-model-runs)
- [Dashboard](#dashboard)
- [Output](#output)
- [Project Layout](#project-layout)
- [Testing](#testing)
- [Documentation](#documentation)
- [Resources](#resources)
- [AI Usage](#ai-usage)

## Description

**Call Me Maybe** is a **function-calling** engine built on **constrained decoding**. Given a set of **function definitions** (name, description and typed parameters) and a list of natural-language **prompts**, it produces one structured **JSON function call** per prompt: which function to invoke, and with what arguments.

Small models (the default here is **`Qwen/Qwen3-0.6B`**) are notoriously unreliable at emitting strict JSON: a missing quote or an invented parameter name breaks the whole output. Instead of generating freely and parsing afterwards, this project intervenes **during generation**: at each step it looks at the model's **logits**, computes the set of tokens that keep the output compatible with the **JSON structure and the function schema**, masks out everything else, and only then picks the next token. The result is valid by construction.

Inputs are validated up front with **Pydantic**, the model is accessed through the public API of the bundled **`llm_sdk`**, and results are written to JSON and shown live in a visual **dashboard** that explains the masking in plain language (see [Dashboard](#dashboard)).

## How It Works

```mermaid
flowchart LR
    A[functions_definition.json<br/>+ prompts] --> B[Pydantic<br/>validation]
    B --> C[Model<br/>logits]
    C --> D[Token mask<br/>JSON / schema grammar]
    D --> E[Pick a valid token]
    E --> F{call complete?}
    F -- no --> C
    F -- yes --> G[function_calls.json<br/>+ dashboard]
```

Step by step:

1. **Load and validate** the input JSON files (`functions_definition` + prompts) with **Pydantic**.
2. **Load the model** (`Qwen/Qwen3-0.6B` by default) through the public `llm_sdk` API.
3. For each prompt, generate **token by token**: get the logits, compute the mask of **valid tokens** (JSON/schema), choose a valid token, repeat.
4. **Save** the output to `data/output/function_calls.json` and display it in the dashboard.

## Usage

Everything runs through the **Makefile**; `make run` starts the container and the dashboard at `http://localhost:8000`, opening the browser automatically via `open_dashboard.sh`:

```console
$ make run
```

Ready-made example sets:

```bash
make run-math
make run-strings
make run-regex
make run-hard
make run-models MODELS="Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B-Instruct"
```

Pass arguments manually:

```bash
make run ARGS="--input data/input/function_calling_tests_basic.json --functions_definition data/input/functions_definition.json"
```

See every available option:

```bash
make help
```

## Parallel Multi-Model Runs

Passing several models with `--models` can execute them in **parallel threads** (one thread per model), saving one JSON per model plus a per-prompt comparison in `data/output/model_comparison.json`:

```bash
make run ARGS="--models Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B-Instruct --parallel"
```

## Dashboard

`make run` also starts the live dashboard at `http://localhost:8000` (opened automatically via `open_dashboard.sh`). It is a single self-contained page (`src/dashboard.html`, no external dependencies) in a warm **amber/coral on graphite** palette, with a **paper** theme toggle for a light cream variant.

The dashboard is designed to be readable without a machine-learning background:

- **Plain-language explainer** — a hero and an *"Explícamelo fácil"* section explain, in everyday terms, that the model writes the function call piece by piece, scores every possible next piece (the **logits**), and a mask covers the pieces that would break the JSON/schema format.
- **Consistent colour legend** — everywhere on the page, **mint green ✓ = valid token** (allowed next piece) and **red hatched ✕ = invalid/blocked token** (covered by the mask). The live mask bar and the chosen-token chips use the same code.
- **Worked example** — `fn_add_numbers` with `a = 2`, `b = 3`, step by step: at each slot (function name, parameter `a`, parameter `b`, closing) the allowed chips are shown in green next to the blocked ones in red hatched strikethrough.
- **Glossary** — token, logits, mask, schema/Pydantic, JSON and constrained decoding, defined in one line each.
- **Live view** — status cards, an animated flow diagram (Schema → Prompt → Logits → Mask → Output), the generation pipeline with the valid-vs-blocked mask bar, chosen tokens, current JSON, the rule being applied and the results table.

Under the hood nothing changed: the page polls `GET /state` every **500 ms**, uses `POST /select` to switch the detailed view between models in parallel runs, and keeps the theme toggle. See [`docs/gui.md`](docs/gui.md) for the full tour.

## Output

Each entry in `data/output/function_calls.json` contains:

| Field | Meaning |
|---|---|
| `prompt` | The original natural-language prompt |
| `name` | The selected function name |
| `parameters` | The extracted arguments, typed per the function definition |
| `result` | The executed result of the function call |

The GUI dashboard shows the same result live while generation runs.

## Project Layout

| Path | Contents |
|---|---|
| `call-me-maybe.py` | Entry point |
| `src/` | Engine source code, including `dashboard.py` / `dashboard.html` (live dashboard) |
| `llm_sdk/` | Model access layer (public API used by the engine) |
| `data/` | Input definitions/prompts and generated output |
| `docs/` | Detailed documentation (see below) |
| `tests/` | Test suite |
| `Makefile` | Run targets (`make run`, `make help`, …) |
| `Dockerfile` | Container image for the run environment |
| `pyproject.toml`, `uv.lock` | Project metadata and locked dependencies |
| `open_dashboard.sh` | Opens the dashboard in the browser |

## Testing

The repository includes a `tests/` directory. Example workloads double as end-to-end checks — `make run-math`, `make run-strings`, `make run-regex` and `make run-hard` exercise arithmetic, string, regex and harder prompts respectively. See [`docs/development.md`](docs/development.md) for the development workflow.

## Documentation

Detailed documentation lives in [`docs/`](docs/README.md):

- [`docs/overview.md`](docs/overview.md) — project overview
- [`docs/architecture.md`](docs/architecture.md) — architecture
- [`docs/constrained-decoding.md`](docs/constrained-decoding.md) — how the token masking works
- [`docs/gui.md`](docs/gui.md) — the dashboard: palette, plain-language token explainer and live view
- [`docs/data-and-cli.md`](docs/data-and-cli.md) — data formats and CLI options
- [`docs/development.md`](docs/development.md) — development guide
- [`docs/improvements.md`](docs/improvements.md) — 7 implemented improvement recommendations

## Resources

- [`docs/constrained-decoding.md`](docs/constrained-decoding.md) — the decoding approach used in this project
- [Pydantic documentation](https://docs.pydantic.dev/latest/) — input validation
- [Qwen3-0.6B on Hugging Face](https://huggingface.co/Qwen/Qwen3-0.6B) — the default model
- [JSON Schema](https://json-schema.org/) — schema concepts behind the token mask

## AI Usage

AI assistance was used to help draft and structure this README (including translating it from Spanish).

*This project has been created as part of the 42 curriculum by agalvan-.*
