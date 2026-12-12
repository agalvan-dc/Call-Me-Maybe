from src.heuristics import extract_signals, infer_arg_candidates, rank_functions
from src.models import FunctionDef


def _fn(name: str, desc: str, props: dict, required=None):
    schema = {"type": "object", "properties": props}
    if required is not None:
        schema["required"] = required
    return FunctionDef(name=name, description=desc, parameters=schema)


def test_extract_signals_numbers_and_quotes():
    sig = extract_signals("Repeat '-' 10 times and then say 'hello'")
    assert 10.0 in sig.numbers
    assert "-" in sig.quoted
    assert "hello" in sig.quoted


def test_rank_prefers_greet_for_greet_prompt():
    funcs = [
        _fn(
            "fn_format_user",
            "Format user",
            {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "active": {"type": "boolean"},
            },
            ["name", "age", "active"],
        ),
        _fn(
            "fn_greet",
            "Greet user",
            {"name": {"type": "string"}},
            ["name"],
        ),
        _fn(
            "fn_get_square_root",
            "Square root",
            {"a": {"type": "number"}},
            ["a"],
        ),
    ]
    ranked = rank_functions(funcs, "Greet Alice.")
    assert ranked[0][0].name == "fn_greet"


def test_rank_prefers_discount_for_percent_prompt():
    funcs = [
        _fn(
            "fn_add_numbers",
            "Add",
            {"a": {"type": "number"}, "b": {"type": "number"}},
            ["a", "b"],
        ),
        _fn(
            "fn_calculate_discount",
            "Discount",
            {
                "price": {"type": "number"},
                "discount_percent": {"type": "number"},
            },
            ["price", "discount_percent"],
        ),
    ]
    ranked = rank_functions(
        funcs,
        "Calculate the final price for a 200 item with a 15 percent discount.",
    )
    assert ranked[0][0].name == "fn_calculate_discount"


def test_infer_arg_candidates_for_discount():
    fn = _fn(
        "fn_calculate_discount",
        "Discount",
        {
            "price": {"type": "number"},
            "discount_percent": {"type": "number"},
        },
        ["price", "discount_percent"],
    )
    hints = infer_arg_candidates(fn, "Apply a 50% discount to a price of 99.99.")
    assert hints["price"] == 99.99
    assert hints["discount_percent"] == 50.0


def test_infer_arg_candidates_for_repeat():
    fn = _fn(
        "fn_repeat_string",
        "Repeat",
        {"text": {"type": "string"}, "times": {"type": "integer"}},
        ["text", "times"],
    )
    hints = infer_arg_candidates(fn, "Repeat '-' 10 times.")
    assert hints["text"] == "-"
    assert hints["times"] == 10
