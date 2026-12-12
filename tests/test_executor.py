from src.executor import execute_call


def test_execute_add() -> None:
    assert execute_call("fn_add_numbers", {"a": 2, "b": 3}) == 5
    assert execute_call("fn_add_numbers", {"a": -1.5, "b": 2.0}) == 0.5


def test_execute_multiply() -> None:
    assert execute_call("fn_multiply_numbers", {"a": 4, "b": 5}) == 20


def test_execute_greet() -> None:
    assert execute_call("fn_greet", {"name": "Alice"}) == "Hello, Alice!"


def test_execute_reverse() -> None:
    assert execute_call("fn_reverse_string", {"s": "abc"}) == "cba"


def test_execute_sqrt() -> None:
    assert execute_call("fn_get_square_root", {"a": 9}) == 3


def test_execute_regex() -> None:
    result = execute_call(
        "fn_substitute_string_with_regex",
        {
            "source_string": "hello world",
            "regex": "world",
            "replacement": "there",
        },
    )
    assert result == "hello there"


def test_execute_unknown() -> None:
    assert execute_call("fn_unknown", {"x": 1}) is None


def test_execute_bad_params() -> None:
    assert execute_call("fn_add_numbers", {"a": "x", "b": 2}) is None
