"""Grammar helpers for constrained JSON value generation."""

from __future__ import annotations

from typing import Any


def normalize_type(schema: dict[str, Any] | str | None) -> str:
    """Return a normalized lowercase type name from a schema fragment."""
    if isinstance(schema, str):
        return schema.lower()
    if not isinstance(schema, dict):
        return "string"
    raw = schema.get("type", "string")
    if isinstance(raw, list):
        # Pick the first non-null type for simplicity.
        for item in raw:
            if str(item).lower() != "null":
                return str(item).lower()
        return "string"
    return str(raw).lower()


def number_status(value: str) -> str:
    """Classify a JSON number candidate: complete, partial, or invalid."""
    if not value:
        return "partial"
    i = 0
    n = len(value)
    if value[i] == "-":
        i += 1
        if i == n:
            return "partial"
    if i >= n:
        return "invalid"
    if value[i] == "0":
        i += 1
    elif "1" <= value[i] <= "9":
        i += 1
        while i < n and value[i].isdigit():
            i += 1
    else:
        return "invalid"
    if i == n:
        return "complete"
    if value[i] == ".":
        i += 1
        if i == n or not value[i].isdigit():
            return "partial" if i == n else "invalid"
        while i < n and value[i].isdigit():
            i += 1
        if i == n:
            return "complete"
    if value[i] in "eE":
        i += 1
        if i == n:
            return "partial"
        if value[i] in "+-":
            i += 1
            if i == n:
                return "partial"
        if i >= n or not value[i].isdigit():
            return "invalid"
        while i < n and value[i].isdigit():
            i += 1
        if i == n:
            return "complete"
        return "invalid"
    return "invalid"


def is_valid_number(value: str) -> bool:
    """Return True when value is a complete JSON number."""
    return number_status(value) == "complete"


def string_token_status(
    piece: str, escaped: bool, struct: str
) -> tuple[bool, bool, bool, int]:
    """Validate a token as JSON string content.

    Returns ``(ok, escaped_at_end, terminated, quote_idx)``.
    When terminated, ``quote_idx`` is the index of the closing quote inside
    ``piece`` and the remaining suffix must be a prefix of ``struct``.
    """
    for idx, ch in enumerate(piece):
        if escaped:
            if ch in '"\\/bfnrtu':
                escaped = False
            else:
                return False, False, False, -1
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            tail = piece[idx + 1:]
            if struct.startswith(tail):
                return True, False, True, idx
            return False, False, False, -1
        elif ord(ch) < 0x20:
            return False, False, False, -1
    return True, escaped, False, -1


def coerce_value(value: Any, schema: dict[str, Any] | str | None) -> Any:
    """Coerce a generated value to the type declared by schema."""
    kind = normalize_type(schema)
    if kind in ("number", "float", "integer", "int"):
        text = str(value).strip()
        try:
            if kind in ("integer", "int"):
                return int(float(text))
            if "." in text or "e" in text.lower():
                return float(text)
            return int(text)
        except (ValueError, TypeError, OverflowError):
            return value
    if kind in ("boolean", "bool"):
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() == "true"
    if kind == "null":
        return None
    if kind == "string":
        return "" if value is None else str(value)
    return value
