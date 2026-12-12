"""Lightweight web dashboard for visualizing constrained generation."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable


def _empty_model_state(model: str = "") -> dict[str, Any]:
    return {
        "status": "Iniciando",
        "model": model,
        "total": 0,
        "done": 0,
        "current_prompt": "",
        "current_function": "",
        "token_count": 0,
        "last_token": "",
        "last_label": "",
        "last_reason": "",
        "last_mask": None,
        "tokens": [],
        "results": [],
    }


class DashboardState:
    """Thread-safe state shared between engine(s) and web UI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status = "Iniciando"
        self.model = ""
        self.total = 0
        self.done = 0
        self.current_prompt = ""
        self.current_function = ""
        self.token_count = 0
        self.last_token = ""
        self.last_label = ""
        self.last_reason = ""
        self.last_mask: dict[str, int] | None = None
        self.tokens: list[dict[str, Any]] = []
        self.logs: list[str] = []
        self.results: list[dict[str, Any]] = []
        self.prompt_handler: Callable[[str], dict[str, Any]] | None = None
        # Parallel/multi-model support
        self.models: dict[str, dict[str, Any]] = {}
        self.selected_model: str = ""

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot."""
        with self._lock:
            return {
                "status": self.status,
                "model": self.model,
                "total": self.total,
                "done": self.done,
                "current_prompt": self.current_prompt,
                "current_function": self.current_function,
                "token_count": self.token_count,
                "last_token": self.last_token,
                "last_label": self.last_label,
                "last_reason": self.last_reason,
                "last_mask": self.last_mask,
                "tokens": list(self.tokens[-80:]),
                "logs": list(self.logs[-120:]),
                "results": list(self.results),
                "selected_model": self.selected_model,
                "models": {
                    name: {
                        **data,
                        "tokens": list(data.get("tokens", [])[-40:]),
                        "results": list(data.get("results", [])),
                    }
                    for name, data in self.models.items()
                },
            }

    def log(self, message: str) -> None:
        """Append a log line."""
        with self._lock:
            stamp = time.strftime("%H:%M:%S")
            self.logs.append(f"[{stamp}] {message}")

    def _ensure_model(self, model: str) -> dict[str, Any]:
        if model not in self.models:
            self.models[model] = _empty_model_state(model)
        return self.models[model]

    def _sync_top(self, model: str) -> None:
        """Mirror selected model into top-level fields for compatibility."""
        if not model:
            return
        m = self._ensure_model(model)
        self.selected_model = model
        self.model = model
        self.status = m.get("status", self.status)
        self.total = int(m.get("total", 0))
        self.done = int(m.get("done", 0))
        self.current_prompt = str(m.get("current_prompt", ""))
        self.current_function = str(m.get("current_function", ""))
        self.token_count = int(m.get("token_count", 0))
        self.last_token = str(m.get("last_token", ""))
        self.last_label = str(m.get("last_label", ""))
        self.last_reason = str(m.get("last_reason", ""))
        self.last_mask = m.get("last_mask")
        self.tokens = list(m.get("tokens", []))
        self.results = list(m.get("results", []))

    def reset_for_model(self, model: str) -> None:
        """Reset per-model state while keeping logs."""
        with self._lock:
            self._ensure_model(model)
            m = _empty_model_state(model)
            m["status"] = "Cargando modelo"
            self.models[model] = m
            self._sync_top(model)
            stamp = time.strftime("%H:%M:%S")
            self.logs.append(f"[{stamp}] Cargando modelo: {model}")

    def handle_event(self, event: dict[str, Any]) -> None:
        """Update state from a visualizer event."""
        etype = event.get("type")
        with self._lock:
            model = str(
                event.get("model") or self.selected_model or self.model or ""
            )
            if not model and etype in {
                "prompt_start", "token", "prompt_result", "summary", "error"
            }:
                model = "_default"
            if model:
                self._ensure_model(model)
                if not self.selected_model:
                    self.selected_model = model
            m = self.models.get(model) if model else None

            if etype == "header":
                self.logs.append(f"=== {event.get('title', '')} ===")
            elif etype == "info":
                msg = str(event.get("message", ""))
                self.logs.append(f"• {msg}")
                if msg.startswith("Model:"):
                    model = msg.split(":", 1)[1].strip()
                    self._ensure_model(model)
                    self._sync_top(model)
                    m = self.models[model]
                if "Prompts:" in msg:
                    if m is None:
                        model = self.selected_model or self.model or "_default"
                        self._ensure_model(model)
                        if not self.selected_model:
                            self.selected_model = model
                        m = self.models[model]
                    try:
                        part = msg.split("Prompts:")[1].strip()
                        m["total"] = int(part.split()[0])
                    except Exception:
                        pass
            elif etype == "prompt_start":
                if m is None:
                    return
                m["current_prompt"] = str(event.get("prompt", ""))
                m["current_function"] = ""
                m["tokens"] = []
                m["last_token"] = ""
                m["last_label"] = ""
                m["last_mask"] = None
                m["last_reason"] = ""
                m["status"] = "Generando"
                total = int(event.get("total", m.get("total", 0) or 0))
                idx = int(event.get("index", 0))
                m["total"] = total
                self.logs.append(
                    f"[{model}] [{idx}/{total}] {m['current_prompt']}"
                )
            elif etype == "token":
                if m is None:
                    return
                chosen = str(event.get("chosen", ""))
                label = str(event.get("label", ""))
                excluded = int(event.get("excluded", 0))
                total = int(event.get("total", 0))
                reason = str(event.get("reason", ""))
                m["token_count"] = int(m.get("token_count", 0)) + 1
                m["last_token"] = chosen
                m["last_label"] = label
                m["last_reason"] = reason
                m["last_mask"] = {"excluded": excluded, "total": total}
                m.setdefault("tokens", []).append({
                    "chosen": chosen.replace("\n", "\\n"),
                    "label": label,
                    "excluded": excluded,
                })
                if label == "name":
                    m["current_function"] = (
                        str(m.get("current_function", "")) + chosen
                    )
            elif etype == "prompt_result":
                if m is None:
                    return
                name = str(event.get("name", ""))
                params = event.get("parameters", {})
                result = event.get("result")
                if isinstance(params, dict):
                    m["current_function"] = name
                row = {
                    "prompt": m.get("current_prompt", ""),
                    "name": name,
                    "parameters": params,
                    "result": result,
                }
                m.setdefault("results", []).append(row)
                m["done"] = len(m["results"])
                self.logs.append(
                    f"[{model}] -> {name}({params}) = {result}"
                )
            elif etype == "summary":
                if m is None:
                    return
                m["status"] = "Completado"
                self.logs.append(
                    f"[{model}] Completado: {event.get('total')} prompts en "
                    f"{float(event.get('elapsed', 0.0)):.2f}s"
                )
            elif etype == "error":
                if m is not None:
                    m["status"] = "Error"
                self.status = "Error"
                self.logs.append(
                    f"[{model}] ERROR: {event.get('message', '')}"
                )

            # keep top-level in sync (selected model preferred)
            active = self.selected_model or model
            if active:
                self._sync_top(active)

            # global status: running if any running
            statuses = [str(v.get("status", "")) for v in self.models.values()]
            if any(s == "Generando" for s in statuses):
                self.status = "Generando"
            elif any(
                s in ("Cargando modelo", "Iniciando") for s in statuses
            ):
                self.status = "Cargando"
            elif statuses and all(s == "Completado" for s in statuses):
                self.status = "Completado"
            elif any(s == "Error" for s in statuses) and not any(
                s == "Generando" for s in statuses
            ):
                self.status = "Completado con errores"


def _load_html() -> bytes:
    html_path = Path(__file__).with_name("dashboard.html")
    return html_path.read_bytes()


def make_handler(state: DashboardState) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP handler bound to a dashboard state."""
    html = _load_html()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, data: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/index"):
                body = html
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/state":
                self._send_json(state.snapshot())
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/select":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json({"ok": False, "error": "Invalid JSON"}, 400)
                    return
                model = str(payload.get("model", ""))
                with state._lock:
                    if model in state.models:
                        state._sync_top(model)
                        self._send_json({"ok": True})
                    else:
                        self._send_json(
                            {"ok": False, "error": "Unknown model"}, 404
                        )
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler


def run_dashboard(
    state: DashboardState,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Start dashboard server in a daemon thread and return it."""
    server = ThreadingHTTPServer((host, port), make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
