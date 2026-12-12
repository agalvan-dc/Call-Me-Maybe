from src.grammar import (
    coerce_value,
    is_valid_number,
    normalize_type,
    number_status,
)


def test_number_status() -> None:
    assert number_status("0") == "complete"
    assert number_status("-12") == "complete"
    assert number_status("3.14") == "complete"
    assert number_status("1e-3") == "complete"
    assert number_status("-") == "partial"
    assert number_status("1.") == "partial"
    assert number_status("01") == "invalid"
    assert is_valid_number("42")


def test_normalize_type() -> None:
    assert normalize_type({"type": "number"}) == "number"
    assert normalize_type({"type": ["null", "string"]}) == "string"
    assert normalize_type("integer") == "integer"
    assert normalize_type(None) == "string"


def test_coerce_value() -> None:
    assert coerce_value("42", {"type": "number"}) == 42
    assert coerce_value("3.5", {"type": "number"}) == 3.5
    assert coerce_value("true", {"type": "boolean"}) is True
    assert coerce_value("false", {"type": "boolean"}) is False
    assert coerce_value(7, {"type": "string"}) == "7"
