"""Command-line interface for the Call Me Maybe engine."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


DEFAULT_FUNCTIONS = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calls.json")
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


@dataclass(frozen=True)
class CLIConfig:
    """Parsed command-line configuration."""

    functions_definition: Path
    input: Path
    output: Path
    model: str
    models: list[str]
    visualize: bool
    verbose: bool
    gui: bool
    port: int
    parallel: bool
    max_retries: int
    best_of_n: int
    prompt_workers: int
    heuristics: bool


def _parse_models(model: str, models: str | None) -> list[str]:
    """Return the list of models to run."""
    if models:
        items = [m.strip() for m in models.split(",") if m.strip()]
        if items:
            return items
    return [model]


def parse_args(argv: list[str] | None = None) -> CLIConfig:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="call-me-maybe",
        description="Constrained function-calling engine (Call Me Maybe).",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS,
        help="Path to the function definitions JSON file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to the output JSON file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="HuggingFace model name (default: Qwen/Qwen3-0.6B).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model names to test (parallel by default).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Show a visual summary of the generation process.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show token-by-token decoding details (implies --visualize).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch web dashboard to visualize generation in real time.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for --gui dashboard (default: 8000).",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run models in parallel (auto if >1).",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Force sequential model execution.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Semantic-validation retries per prompt (default: 2).",
    )
    parser.add_argument(
        "--best-of-n",
        type=int,
        default=1,
        help="Generate N candidates per prompt and pick best (default: 1).",
    )
    parser.add_argument(
        "--prompt-workers",
        type=int,
        default=1,
        help="Prompt-level worker threads per model (default: 1).",
    )
    parser.add_argument(
        "--no-heuristics",
        action="store_true",
        help="Disable heuristic reranking/arg-hints/few-shot selection.",
    )
    args = parser.parse_args(argv)
    visualize = bool(args.visualize or args.verbose or args.gui)
    selected = _parse_models(args.model, args.models)
    parallel = bool(
        args.parallel or (len(selected) > 1 and not args.sequential)
    )
    return CLIConfig(
        functions_definition=args.functions_definition,
        input=args.input,
        output=args.output,
        model=selected[0],
        models=selected,
        visualize=visualize,
        verbose=bool(args.verbose),
        gui=bool(args.gui),
        port=int(args.port),
        parallel=parallel,
        max_retries=max(0, int(args.max_retries)),
        best_of_n=max(1, int(args.best_of_n)),
        prompt_workers=max(1, int(args.prompt_workers)),
        heuristics=not bool(args.no_heuristics),
    )
