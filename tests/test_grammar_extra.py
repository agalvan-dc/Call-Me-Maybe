from src.grammar import (
    coerce_value,
    is_valid_number,
    normalize_type,
    number_status,
    string_token_status,
)


def test_number_status_edge_cases() -> None:
    # empty string is treated as partial (incomplete number start) by this grammar
    assert number_status("") in ("invalid", "partial")
    assert number_status("-0") == "complete"
    assert number_status("0.0") == "complete"
    assert number_status("-0.5") == "complete"
    assert number_status("10e2") == "complete"
    assert number_status("10E+2") == "complete"
    assert number_status("10E-2") == "complete"
    assert number_status("1.") == "partial"
    assert number_status("1e") == "partial"
    assert number_status("1e-") == "partial"
    assert number_status("-.") == "invalid"
    assert number_status("00") == "invalid"
    assert number_status("01.2") == "invalid"
    assert number_status("+1") == "invalid"
    assert number_status("1..2") == "invalid"
    assert is_valid_number("-123.45e+6")


def test_normalize_type_variants() -> None:
    assert normalize_type({"type": "integer"}) == "integer"
    assert normalize_type({"type": ["null", "number"]}) == "number"
    assert normalize_type({"type": ["boolean", "null"]}) == "boolean"
    assert normalize_type(["string"]) == "string"
    assert normalize_type({}) == "string"


def test_coerce_value_more() -> None:
    assert coerce_value("10", {"type": "integer"}) == 10
    assert coerce_value("10.0", {"type": "number"}) == 10
    assert coerce_value(" 7 ", {"type": "number"}) == 7
    assert coerce_value("hello", {"type": "string"}) == "hello"
    assert coerce_value("notabool", {"type": "boolean"}) is False
    assert coerce_value(True, {"type": "boolean"}) is True


def test_string_token_status_basic() -> None:
    # normal content, not terminated
    ok, escaped, terminated, qidx = string_token_status("abc", False, '"')
    assert ok is True
    assert escaped is False
    assert terminated is False
    assert qidx == -1

    # closing quote
    ok, escaped, terminated, qidx = string_token_status('abc"', False, '",')
    assert ok is True
    assert terminated is True
    assert qidx == 3

    # invalid control char
    ok, *_ = string_token_status("a\nb", False, '"')
    assert ok is False
