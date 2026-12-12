"""Terminal visualization helpers for the constrained generation process."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
RED = "\033[31m"


@dataclass
class GenerationTrace:
    """Trace of one constrained generation step."""

    label: str
    chosen: str
    excluded: int
    total: int
    reason: str = ""


class Visualizer:
    """Pretty terminal output and event emission for generation."""

    def __init__(
        self,
        enabled: bool = False,
        verbose: bool = False,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.enabled = enabled
        self.verbose = verbose
        self.on_event = on_event

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                pass

    def header(self, title: str) -> None:
        """Print a section header."""
        self._emit({"type": "header", "title": title})
        if not self.enabled:
            return
        line = "═" * 72
        print(f"\n{BOLD}{CYAN}{line}{RESET}")
        print(f"{BOLD}{CYAN}  {title}{RESET}")
        print(f"{BOLD}{CYAN}{line}{RESET}")

    def info(self, message: str) -> None:
        """Print an informational line."""
        self._emit({"type": "info", "message": message})
        if not self.enabled:
            return
        print(f"{DIM}  • {message}{RESET}")

    def prompt_start(self, index: int, total: int, prompt: str) -> None:
        """Print prompt processing start."""
        self._emit({
            "type": "prompt_start",
            "index": index,
            "total": total,
            "prompt": prompt,
        })
        if not self.enabled:
            return
        print(f"\n{BOLD}{YELLOW}[{index}/{total}]{RESET} {prompt}")

    def token_step(self, trace: GenerationTrace) -> None:
        """Print one token-selection step (verbose mode)."""
        self._emit({
            "type": "token",
            "label": trace.label,
            "chosen": trace.chosen,
            "excluded": trace.excluded,
            "total": trace.total,
            "reason": trace.reason,
        })
        if not self.enabled or not self.verbose:
            return
        chosen = trace.chosen.replace("\n", "\\n")
        print(
            f"  {DIM}{trace.label:<12}{RESET} "
            f"pick={GREEN}{chosen!r}{RESET} "
            f"{DIM}masked={trace.excluded}/{trace.total}{RESET}"
            f"{DIM}{'  ' + trace.reason if trace.reason else ''}{RESET}"
        )

    def prompt_result(
        self, name: str, params: dict[str, object], result: Any = None
    ) -> None:
        """Print the final function call for a prompt."""
        self._emit({
            "type": "prompt_result",
            "name": name,
            "parameters": params,
            "result": result,
        })
        if not self.enabled:
            return
        extra = f" => {result!r}" if result is not None else ""
        print(f"  {GREEN}↳ {name}{RESET}({MAGENTA}{params}{RESET}){extra}")

    def summary(self, total: int, elapsed: float, output: str) -> None:
        """Print final summary."""
        self._emit({
            "type": "summary",
            "total": total,
            "elapsed": elapsed,
            "output": output,
        })
        if not self.enabled:
            return
        msg = f"✔ {total} prompts processed in {elapsed:.2f}s"
        print(f"\n{BOLD}{GREEN}{msg}{RESET}")
        print(f"{DIM}  output: {output}{RESET}")

    def error(self, message: str) -> None:
        """Print an error message."""
        self._emit({"type": "error", "message": message})
        print(f"{BOLD}{RED}Error:{RESET} {message}")
