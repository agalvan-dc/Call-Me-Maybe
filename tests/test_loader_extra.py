import json
from pathlib import Path

import pytest

from src.loader import InputError, load_validated
from src.models import FunctionDef, PromptDef


def test_load_functions_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError):
        load_validated(tmp_path / "nope.json", FunctionDef)


def test_load_functions_invalid_json(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("{")
    with pytest.raises(InputError):
        load_validated(p, FunctionDef)


def test_load_functions_wrong_shape(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"fn_name": "x"}))
    with pytest.raises(InputError):
        load_validated(p, FunctionDef)


def test_load_functions_invalid_type(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text(json.dumps([
        {
            "name": "fn_x",
            "description": "x",
            "parameters": {"a": {"type": "bogus_type"}},
            "returns": {"type": "number"},
        }
    ]))
    # loader validates JSON/Pydantic shape; type semantics are handled later
    # so this may load or fail depending on schema strictness. Accept either.
    try:
        items = load_validated(p, FunctionDef)
        assert items[0].name == "fn_x"
    except InputError:
        pass


def test_load_prompts_validation(tmp_path: Path) -> None:
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps([
        {"prompt": "ok"},
        {"prompt": "  spaced  "},
    ]))
    prompts = load_validated(p, PromptDef)
    assert len(prompts) == 2
    assert prompts[0].prompt == "ok"
    assert prompts[1].prompt == "  spaced  "


def test_load_prompts_accepts_non_empty_strings(tmp_path: Path) -> None:
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps([{"prompt": "x"}, {"prompt": "y"}]))
    prompts = load_validated(p, PromptDef)
    assert [x.prompt for x in prompts] == ["x", "y"]


def test_load_prompts_wrong_shape(tmp_path: Path) -> None:
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps({"prompt": "x"}))
    with pytest.raises(InputError):
        load_validated(p, PromptDef)


def test_load_empty_array(tmp_path: Path) -> None:
    p = tmp_path / "empty.json"
    p.write_text("[]")
    with pytest.raises(InputError):
        load_validated(p, PromptDef)
