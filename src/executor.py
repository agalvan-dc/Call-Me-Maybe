"""Execute known function calls to produce a concrete result (bonus/demo)."""

from __future__ import annotations

import math
import re
from typing import Any


def _num(value: float) -> int | float:
    """Return int when value is whole."""
    if float(value).is_integer():
        return int(value)
    return float(value)


def execute_call(name: str, parameters: dict[str, Any]) -> Any:
    """Return the result of a known function call, or None."""
    try:
        if name == "fn_add_numbers":
            return _num(float(parameters["a"]) + float(parameters["b"]))
        if name == "fn_subtract_numbers":
            return _num(float(parameters["a"]) - float(parameters["b"]))
        if name == "fn_multiply_numbers":
            return _num(float(parameters["a"]) * float(parameters["b"]))
        if name == "fn_divide_numbers":
            b = float(parameters["b"])
            if b == 0:
                return None
            return _num(float(parameters["a"]) / b)
        if name == "fn_power":
            base = float(parameters["base"])
            exponent = float(parameters["exponent"])
            return _num(base ** exponent)
        if name == "fn_get_square_root":
            return _num(math.sqrt(float(parameters["a"])))
        if name == "fn_greet":
            return f"Hello, {parameters['name']}!"
        if name == "fn_reverse_string":
            return str(parameters["s"])[::-1]
        if name == "fn_uppercase_string":
            return str(parameters["s"]).upper()
        if name == "fn_concat_strings":
            return str(parameters["first"]) + str(parameters["second"])
        if name == "fn_repeat_string":
            text = str(parameters["text"])
            times = int(float(parameters["times"]))
            if times < 0:
                return None
            return text * times
        if name == "fn_substitute_string_with_regex":
            return re.sub(
                str(parameters["regex"]),
                str(parameters["replacement"]),
                str(parameters["source_string"]),
            )
        if name == "fn_is_even":
            return int(float(parameters["n"])) % 2 == 0
        if name == "fn_is_greater":
            return float(parameters["a"]) > float(parameters["b"])
        if name == "fn_clamp_number":
            value = float(parameters["value"])
            min_v = float(parameters["min_value"])
            max_v = float(parameters["max_value"])
            if min_v > max_v:
                min_v, max_v = max_v, min_v
            return _num(min(max(value, min_v), max_v))
        if name == "fn_make_full_name":
            first = str(parameters["first_name"]).strip()
            last = str(parameters["last_name"]).strip()
            return f"{first} {last}".strip()
        if name == "fn_format_user":
            name_val = str(parameters["name"])
            age = int(float(parameters["age"]))
            active = bool(parameters["active"])
            status = "active" if active else "inactive"
            return f"{name_val} ({age}, {status})"
        if name == "fn_calculate_discount":
            price = float(parameters["price"])
            discount = float(parameters["discount_percent"])
            return _num(price * (1 - discount / 100))
    except Exception:
        return None
    return None
