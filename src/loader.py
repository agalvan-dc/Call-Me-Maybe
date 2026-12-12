"""Load and validate JSON input files with clear error handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class InputError(ValueError):
    """Raised when an input file cannot be loaded or validated."""


def load_json_array(path: Path) -> list[object]:
    """Read a JSON file and ensure the top-level value is an array."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise InputError(f"File not found: {path}") from exc
    except OSError as exc:
        raise InputError(f"Cannot read file {path}: {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InputError(
            f"Invalid JSON in {path}: line {exc.lineno}, column {exc.colno}: "
            f"{exc.msg}"
        ) from exc

    if not isinstance(data, list):
        raise InputError(
            f"Expected a JSON array in {path}, got {type(data).__name__}."
        )
    return data


def load_validated(path: Path, model: type[T]) -> list[T]:
    """Load a JSON array and validate each item against a Pydantic model."""
    items = load_json_array(path)
    validated: list[T] = []
    errors: list[str] = []
    for index, item in enumerate(items):
        try:
            validated.append(model.model_validate(item))
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            )
            errors.append(f"item {index}: {details}")
    if errors:
        joined = "\n  - ".join(errors)
        raise InputError(f"Validation failed for {path}:\n  - {joined}")
    if not validated:
        raise InputError(f"No valid items found in {path}.")
    return validated
