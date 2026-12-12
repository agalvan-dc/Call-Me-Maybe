import json
from pathlib import Path

from src.loader import InputError, load_validated
from src.models import FunctionDef, PromptDef


def _raises_input_error(fn) -> None:
    try:
        fn()
    except InputError:
        return
    raise AssertionError("Expected InputError")


def test_load_valid_prompts(tmp_path: Path) -> None:
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps([{"prompt": "hi"}]), encoding="utf-8")
    items = load_validated(p, PromptDef)
    assert len(items) == 1
    assert items[0].prompt == "hi"


def test_load_missing_file(tmp_path: Path) -> None:
    _raises_input_error(
        lambda: load_validated(tmp_path / "nope.json", PromptDef)
    )


def test_load_invalid_json(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("{oops", encoding="utf-8")
    _raises_input_error(lambda: load_validated(p, PromptDef))


def test_load_schema_validation(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text(json.dumps([{"prompt": 123}]), encoding="utf-8")
    _raises_input_error(lambda: load_validated(p, PromptDef))


def test_load_function_defs(tmp_path: Path) -> None:
    p = tmp_path / "fns.json"
    p.write_text(json.dumps([{
        "name": "fn_x",
        "description": "x",
        "parameters": {"a": {"type": "number"}},
        "returns": {"type": "number"}
    }]), encoding="utf-8")
    items = load_validated(p, FunctionDef)
    assert items[0].name == "fn_x"
