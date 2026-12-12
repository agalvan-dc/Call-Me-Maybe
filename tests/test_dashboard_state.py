from src.dashboard import DashboardState


def test_dashboard_state_snapshot_defaults() -> None:
    state = DashboardState()
    snap = state.snapshot()
    assert snap["status"] == "Iniciando"
    assert snap["done"] == 0
    assert snap["results"] == []
    assert snap["tokens"] == []


def test_dashboard_state_events_flow() -> None:
    state = DashboardState()
    state.handle_event({"type": "header", "title": "Call Me Maybe"})
    state.handle_event({"type": "info", "message": "Model: fake"})
    state.handle_event({"type": "info", "message": "Prompts: 2"})
    state.handle_event({
        "type": "prompt_start",
        "index": 1,
        "total": 2,
        "prompt": "What is the sum of 2 and 3?",
    })
    state.handle_event({
        "type": "token",
        "label": "name",
        "chosen": "fn_add_numbers",
        "excluded": 100,
        "total": 200,
        "reason": "",
    })
    state.handle_event({
        "type": "prompt_result",
        "name": "fn_add_numbers",
        "parameters": {"a": 2, "b": 3},
        "result": 5,
    })
    state.handle_event({
        "type": "summary",
        "total": 1,
        "elapsed": 0.5,
        "output": "out.json",
    })

    snap = state.snapshot()
    assert snap["model"] == "fake"
    assert snap["total"] == 2
    assert snap["done"] == 1
    assert snap["current_function"] == "fn_add_numbers"
    assert snap["last_mask"]["excluded"] == 100
    assert snap["results"][0]["result"] == 5
    assert snap["status"] == "Completado"


def test_dashboard_state_reset_for_model() -> None:
    state = DashboardState()
    state.handle_event({"type": "info", "message": "Prompts: 1"})
    state.handle_event({
        "type": "prompt_result",
        "name": "fn_greet",
        "parameters": {"name": "A"},
        "result": "Hello, A!",
    })
    assert state.snapshot()["done"] == 1
    state.reset_for_model("model-x")
    snap = state.snapshot()
    assert snap["model"] == "model-x"
    assert snap["done"] == 0
    assert snap["results"] == []
    assert snap["status"] == "Cargando modelo"
