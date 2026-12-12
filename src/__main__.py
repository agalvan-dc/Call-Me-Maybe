"""Entry point for ``python -m src``."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from src.cli import CLIConfig, parse_args
from src.display import Visualizer
from src.engine import ConstrainedEngine
from src.executor import execute_call
from src.loader import InputError, load_validated
from src.models import FunctionDef, PromptDef


def _slug_model(name: str) -> str:
    """Convert a model name into a filename-safe slug."""
    out = []
    for ch in name:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "model"


def _output_for_model(base: Path, model: str, many: bool) -> Path:
    """Return output path for a model run."""
    if not many:
        return base
    if base.suffix:
        return base.with_name(f"{base.stem}__{_slug_model(model)}{base.suffix}")
    return base / f"function_calls__{_slug_model(model)}.json"


def _with_model_event(
    on_event: object | None, model_name: str
):
    """Wrap an event callback to inject model name."""
    if on_event is None:
        return None

    def _wrapped(event: dict[str, object]) -> None:
        if "model" not in event:
            event = {**event, "model": model_name}
        try:
            on_event(event)  # type: ignore[misc]
        except Exception:
            pass

    return _wrapped


def _run_one(
    config: CLIConfig,
    model_name: str,
    functions: list[FunctionDef],
    prompts: list[PromptDef],
    viz: Visualizer,
    many: bool,
) -> tuple[dict[str, object], ConstrainedEngine | None]:
    """Run one model and return summary and engine."""
    from llm_sdk import Small_LLM_Model

    output = _output_for_model(config.output, model_name, many)
    viz.header("Call Me Maybe")
    viz.info(f"Model: {model_name}")
    viz.info("Loading model (this may take a while on first run)...")

    slm = Small_LLM_Model(model_name=model_name)
    engine = ConstrainedEngine(
        slm=slm,
        functions=functions,
        prompts=prompts,
        output_path=output,
        visualizer=viz,
        model_name=model_name,
        max_retries=config.max_retries,
        best_of_n=config.best_of_n,
        use_heuristics=config.heuristics,
        prompt_workers=config.prompt_workers,
    )

    start = time.perf_counter()
    results = engine.run()
    elapsed = time.perf_counter() - start
    viz.summary(len(results), elapsed, str(output))
    return {
        "model": model_name,
        "output": str(output),
        "prompts": len(results),
        "elapsed_seconds": round(elapsed, 2),
        "status": "ok",
    }, engine


def _build_comparison_payload(
    config: CLIConfig,
    prompts: list[PromptDef],
    summaries: list[dict[str, object]],
) -> dict[str, object]:
    """Build a model comparison payload with per-prompt output diff."""
    by_model: dict[str, list[dict[str, object]]] = {}
    for summary in summaries:
        if summary.get("status") != "ok":
            continue
        output = str(summary.get("output", ""))
        path = Path(output)
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, list):
            by_model[str(summary.get("model", ""))] = [
                x for x in data if isinstance(x, dict)
            ]

    prompt_rows: list[dict[str, object]] = []
    for i, prompt_def in enumerate(prompts):
        row: dict[str, object] = {"prompt": prompt_def.prompt, "models": {}}
        model_outputs: dict[str, object] = {}
        for model, results in by_model.items():
            result = results[i] if i < len(results) else None
            model_outputs[model] = result
        row["models"] = model_outputs
        # quick agreement check
        names = []
        params = []
        for result in model_outputs.values():
            if isinstance(result, dict):
                names.append(result.get("name"))
                params.append(result.get("parameters"))
        row["same_name"] = len(names) > 0 and all(n == names[0] for n in names)
        row["same_parameters"] = (
            len(params) > 0 and all(p == params[0] for p in params)
        )
        prompt_rows.append(row)

    return {
        "input": str(config.input),
        "functions_definition": str(config.functions_definition),
        "parallel": config.parallel,
        "options": {
            "max_retries": config.max_retries,
            "best_of_n": config.best_of_n,
            "prompt_workers": config.prompt_workers,
            "heuristics": config.heuristics,
        },
        "models": summaries,
        "comparison": prompt_rows,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the constrained function-calling pipeline."""
    viz = Visualizer(enabled=False)
    try:
        config = parse_args(argv)
        on_event = None
        dashboard_server = None
        state = None

        if config.gui:
            from src.dashboard import DashboardState, run_dashboard

            state = DashboardState()
            state.status = "Cargando"
            state.model = config.model
            on_event = state.handle_event
            dashboard_server = run_dashboard(state, port=config.port)
            print(
                f"\033[1;36mDashboard: http://localhost:{config.port}\033[0m"
            )

        viz = Visualizer(
            enabled=config.visualize,
            verbose=config.verbose,
            on_event=on_event,
        )

        viz.header("Call Me Maybe")
        viz.info(f"Functions: {config.functions_definition}")
        viz.info(f"Prompts:   {config.input}")
        viz.info(f"Output:            {config.output}")
        viz.info(f"Models:    {', '.join(config.models)}")
        mode = "sequential"
        if config.parallel and len(config.models) > 1:
            mode = "parallel"
        viz.info(f"Execution:         {mode}")
        viz.info(
            "Quality:           "
            f"retries={config.max_retries} best_of_n={config.best_of_n} "
            f"heuristics={config.heuristics} prompt_workers={config.prompt_workers}"
        )

        functions = load_validated(config.functions_definition, FunctionDef)
        prompts = load_validated(config.input, PromptDef)

        many = len(config.models) > 1
        summaries: list[dict[str, object]] = []
        last_engine: ConstrainedEngine | None = None
        lock = threading.Lock()

        def run_model(model_name: str) -> None:
            nonlocal last_engine
            if state is not None:
                state.reset_for_model(model_name)
            model_viz = Visualizer(
                enabled=config.visualize,
                verbose=config.verbose,
                on_event=_with_model_event(on_event, model_name),
            )
            try:
                summary, engine = _run_one(
                    config, model_name, functions, prompts, model_viz, many
                )
                with lock:
                    summaries.append(summary)
                    last_engine = engine
            except Exception as exc:  # noqa
                model_viz.error(f"Model '{model_name}' failed: {exc}")
                with lock:
                    summaries.append({
                        "model": model_name,
                        "output": "",
                        "prompts": 0,
                        "elapsed_seconds": 0.0,
                        "status": "error",
                        "error": str(exc),
                    })
                if state is not None:
                    state.handle_event({
                        "type": "error",
                        "model": model_name,
                        "message": str(exc),
                    })

        parallel = config.parallel and len(config.models) > 1
        if parallel:
            threads = [
                threading.Thread(
                    target=run_model,
                    args=(model_name,),
                    name=f"model-{_slug_model(model_name)}",
                )
                for model_name in config.models
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        else:
            for model_name in config.models:
                run_model(model_name)

        # stable order for summary
        order = {name: i for i, name in enumerate(config.models)}
        summaries.sort(key=lambda s: order.get(str(s.get("model")), 999))

        if state is not None and last_engine is not None:
            def _handle_prompt(prompt: str) -> dict[str, object]:
                viz.prompt_start(1, 1, prompt)
                result = last_engine._generate_call(prompt)
                name = str(result.get("name", ""))
                raw = result.get("parameters", {})
                params = raw if isinstance(raw, dict) else {}
                exec_result = execute_call(name, params)
                viz.prompt_result(name, params, exec_result)
                viz.summary(1, 0.0, str(config.output))
                out = dict(result)
                out["result"] = exec_result
                return out

            state.prompt_handler = _handle_prompt

        if many:
            summary_path = config.output.with_name("model_comparison.json")
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            payload = _build_comparison_payload(config, prompts, summaries)
            summary_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"\033[1;32mSummary: {summary_path}\033[0m")

        if not config.visualize:
            ok = [s for s in summaries if s.get("status") == "ok"]
            mode = "parallel" if parallel else "sequential"
            print(
                f"\033[1;32mCompleted {len(ok)}/{len(summaries)} model run(s) "
                f"({mode})\033[0m"
            )

        if dashboard_server is not None:
            print(
                "\033[1;36mDashboard activo. Pulsa Ctrl+C para salir.\033[0m"
            )
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
            dashboard_server.shutdown()

        return 0

    except InputError as exc:
        viz.error(str(exc))
        return 1
    except KeyboardInterrupt:
        viz.error("Interrupted by user.")
        return 130
    except OSError as exc:
        viz.error(f"I/O error: {exc}")
        return 1
    except Exception as exc:  # noqa
        viz.error(f"Unexpected error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
