"""Heuristics for improving function/argument selection.

These helpers are used by the constrained engine as soft guidance.
They never replace schema/grammar constraints.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.models import FunctionDef


_WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_QUOTED_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"|`([^`]*)`")


@dataclass(frozen=True)
class PromptSignals:
    """Extracted signals from a natural-language prompt."""

    text: str
    lower: str
    numbers: list[float]
    integers: list[int]
    quoted: list[str]
    has_bool_true: bool
    has_bool_false: bool
    tokens: set[str]


def _is_identifier_char(ch: str) -> bool:
    return ch.isalpha() or ch == "_"


def extract_signals(prompt: str) -> PromptSignals:
    """Extract numbers/strings/boolean hints from prompt."""
    lower = prompt.lower()
    nums: list[float] = []
    ints: list[int] = []
    for m in _NUM_RE.finditer(prompt):
        raw = m.group(0)
        try:
            val = float(raw)
        except ValueError:
            continue
        start, end = m.span()
        before = prompt[start - 1] if start > 0 else " "
        after = prompt[end] if end < len(prompt) else " "
        # skip numbers glued to letters (e.g. 42Student)
        if _is_identifier_char(before) or _is_identifier_char(after):
            continue
        nums.append(val)
        if "." not in raw:
            try:
                ints.append(int(raw))
            except ValueError:
                pass
    quoted: list[str] = []
    for m in _QUOTED_RE.finditer(prompt):
        quoted.append(next(g for g in m.groups() if g is not None))
    has_true = bool(re.search(r"\b(true|yes|active|enabled)\b", lower))
    has_false = bool(re.search(r"\b(false|no|inactive|disabled)\b", lower))
    tokens = {t.lower() for t in _WORD_RE.findall(prompt)}
    return PromptSignals(
        text=prompt,
        lower=lower,
        numbers=nums,
        integers=ints,
        quoted=quoted,
        has_bool_true=has_true,
        has_bool_false=has_false,
        tokens=tokens,
    )


def _fn_haystack(fn: FunctionDef) -> str:
    props = fn.parameters.get("properties", {})
    if not isinstance(props, dict):
        props = fn.parameters
    parts = [fn.name, fn.description]
    parts.append(" ".join(str(k) for k in props.keys()))
    return " ".join(parts).lower()


def score_function(fn: FunctionDef, sig: PromptSignals) -> float:
    """Heuristic score for how well a function matches a prompt."""
    hay = _fn_haystack(fn)
    name = fn.name.lower()
    score = 0.0
    p = sig.lower

    rules: list[tuple[float, list[str], list[str]]] = [
        (8.0, ["add", "sum", "plus"], ["add", "sum"]),
        (8.0, ["subtract", "minus", "difference"], ["subtract", "minus"]),
        (8.0, ["multiply", "product", "times"], ["multiply", "product"]),
        (8.0, ["divide", "division", "divided"], ["divide", "division"]),
        (8.0, ["power", "raised to", "exponent", "to the power"], ["power"]),
        (8.0, ["sqrt", "square root"], ["sqrt", "square_root", "root"]),
        (9.0, ["greet", "hello", "say hi", "say hello"], ["greet", "hello"]),
        (8.0, ["reverse"], ["reverse"]),
        (8.0, ["uppercase", "upper case", "all caps"], ["upper"]),
        (8.0, ["concat", "concatenate", "join", "combine"], ["concat", "join"]),
        (8.0, ["repeat"], ["repeat"]),
        (8.0, ["regex", "substitute", "replace"], ["regex", "substitute"]),
        (8.0, ["even"], ["even"]),
        (8.0, ["greater", "larger than", "more than"], ["greater"]),
        (8.0, ["clamp", "limit", "between"], ["clamp", "limit"]),
        (8.0, ["full name", "first name", "last name"], ["full_name", "full"]),
        (8.0, ["format user", "user record", "user info"], ["format_user"]),
        (8.0, ["discount", "final price", "percent off", "% off"], ["discount"]),
    ]
    for weight, prompt_keys, fn_keys in rules:
        prompt_hit = any(k in p for k in prompt_keys)
        fn_hit = any(k in hay for k in fn_keys)
        if prompt_hit and fn_hit:
            score += weight
        elif prompt_hit and not fn_hit:
            score -= weight * 0.35

    for tok in sig.tokens:
        if len(tok) < 3:
            continue
        if tok in name:
            score += 1.2
        elif tok in hay:
            score += 0.3

    props = fn.parameters.get("properties", {})
    if not isinstance(props, dict):
        props = {}
    n_params = len(props)
    n_nums = len(sig.numbers)
    n_strs = len(sig.quoted)

    if n_nums > 0 and n_strs == 0:
        if any(t in hay for t in ("number", "int", "float", "a", "b")):
            score += 0.8
    if n_strs > 0:
        if any("string" in str(v).lower() for v in props.values()):
            score += 1.0
    if sig.has_bool_true or sig.has_bool_false:
        if any("bool" in str(v).lower() for v in props.values()):
            score += 1.5

    # specific disambiguation
    if "full name" in p or ("first" in p and "last" in p and "name" in p):
        if "full_name" in name or "full" in name:
            score += 6.0
        if name == "fn_greet":
            score -= 4.0
    if "format user" in p or "user record" in p or "user info" in p:
        if "format_user" in name:
            score += 6.0
        if name == "fn_greet":
            score -= 2.0
    is_greet = (
        "greet" in p
        or p.startswith("say hello")
        or "say hello to" in p
    )
    is_user_fmt = (
        "format user" in p
        or "user record" in p
        or "user info" in p
    )
    if is_greet and not is_user_fmt:
        if "greet" in name:
            score += 6.0
        if "format_user" in name:
            score -= 3.0
    if "repeat" in p and "repeat" in name:
        score += 6.0
    has_replace = "replace" in p or "regex" in p or "substitute" in p
    if has_replace and ("regex" in name or "substitute" in name):
        score += 6.0
    has_discount = ("discount" in p or "final price" in p or "percent" in p)
    if has_discount and "discount" in name:
        score += 6.0
    if ("clamp" in p or "limit" in p) and "clamp" in name:
        score += 6.0
    if "even" in p and "even" in name:
        score += 6.0
    if ("greater" in p or "larger than" in p) and "greater" in name:
        score += 6.0
    has_sqrt = "square root" in p or "sqrt" in p
    if has_sqrt and ("sqrt" in name or "root" in name):
        score += 6.0
    has_power = ("power" in p or "raised to" in p or "exponent" in p)
    if has_power and "power" in name:
        score += 6.0
    has_div = ("divide" in p or "divided" in p)
    if has_div and ("divide" in name or "division" in name):
        score += 6.0
    has_mul = ("multiply" in p or "product" in p or "times" in p)
    if has_mul and (
        "multiply" in name or "product" in name
    ):
        score += 6.0
    has_sub = ("subtract" in p or "minus" in p)
    if has_sub and ("subtract" in name or "minus" in name):
        score += 6.0
    has_add = ("sum" in p or "add" in p or "plus" in p)
    if has_add and "discount" not in p:
        if "add" in name or "sum" in name:
            score += 6.0

    # arity preference
    if n_params == 2 and ("and" in p or n_nums == 2 or n_strs == 2):
        score += 0.2
    if n_params == 3 and (n_strs >= 2 or n_nums >= 3 or "active" in p):
        score += 0.2

    return score


def rank_functions(
    functions: list[FunctionDef], prompt: str
) -> list[tuple[FunctionDef, float]]:
    """Return functions sorted by heuristic score (desc)."""
    sig = extract_signals(prompt)
    ranked = [(fn, score_function(fn, sig)) for fn in functions]
    ranked.sort(key=lambda x: (-x[1], x[0].name))
    return ranked


def pick_allowed_functions(
    functions: list[FunctionDef],
    prompt: str,
    *,
    min_score: float = 2.0,
    margin: float = 2.0,
    max_candidates: int = 4,
) -> list[FunctionDef]:
    """Pick a narrowed candidate set when confidence is high."""
    ranked = rank_functions(functions, prompt)
    if not ranked:
        return functions
    best = ranked[0][1]
    if best < min_score:
        return functions
    chosen = [fn for fn, sc in ranked if sc >= best - margin][:max_candidates]
    if len(chosen) == len(functions):
        return functions
    if len(ranked) > 1 and (best - ranked[1][1]) < 0.5 and best < 8.0:
        return functions
    return chosen or functions


def infer_arg_candidates(
    fn: FunctionDef, prompt: str
) -> dict[str, Any]:
    """Infer likely argument values from prompt text."""
    sig = extract_signals(prompt)
    props = fn.parameters.get("properties", {})
    if not isinstance(props, dict):
        props = {}
    out: dict[str, Any] = {}
    used_nums: set[int] = set()
    used_strs: set[int] = set()

    # function-specific patterns first
    name = fn.name.lower()
    p = prompt

    # repeat: "repeat '-' 10 times" / repeat 'ha' 3 times
    if "repeat" in name:
        for key, schema in props.items():
            t = str((schema or {}).get("type", "string")).lower() if isinstance(schema, dict) else str(schema).lower()
            if t == "string" and sig.quoted and 0 not in used_strs:
                out[key] = sig.quoted[0]
                used_strs.add(0)
            if t in ("integer", "int", "number") and sig.integers:
                # prefer integer near 'times' / after quoted text
                cand = sig.integers[-1]
                out[key] = cand

    # discount/price percent
    if "discount" in name:
        percent_val = None
        m_pct = re.search(r"(-?\d+(?:\.\d+)?)\s*%", p)
        if m_pct:
            percent_val = float(m_pct.group(1))
        else:
            m_pct = re.search(r"(-?\d+(?:\.\d+)?)\s*percent", p, re.IGNORECASE)
            if m_pct:
                percent_val = float(m_pct.group(1))
        for key, schema in props.items():
            k = key.lower()
            if "percent" in k or "discount" in k:
                if percent_val is not None:
                    out[key] = percent_val
            elif "price" in k:
                # pick a number that is not the percent number
                for nm in _NUM_RE.finditer(p):
                    raw = nm.group(0)
                    start, end = nm.span()
                    before = p[start - 1] if start > 0 else " "
                    after = p[end] if end < len(p) else " "
                    if _is_identifier_char(before) or _is_identifier_char(after):
                        continue
                    # skip if this number is followed by %
                    tail = p[end:end+2]
                    if "%" in tail:
                        continue
                    val = float(raw)
                    if percent_val is not None and abs(val - percent_val) < 1e-9:
                        # could be same number; only skip when it looked like percent
                        # but we already skipped % case
                        pass
                    out[key] = val
                    break

    # regex substitution
    if "regex" in name or "substitute" in name:
        # common prompt shape: in 'source' replace 'pattern' with 'replacement'
        keys = list(props.keys())
        if len(sig.quoted) >= 3:
            # Heuristic mapping by common names
            for key in keys:
                lk = key.lower()
                if "source" in lk or "text" in lk or "string" in lk:
                    if key not in out and sig.quoted:
                        out[key] = sig.quoted[0]
                elif "regex" in lk or "pattern" in lk:
                    if key not in out and len(sig.quoted) > 1:
                        out[key] = sig.quoted[1]
                elif "replace" in lk:
                    if key not in out and len(sig.quoted) > 2:
                        out[key] = sig.quoted[2]
        elif len(sig.quoted) == 2:
            # try to identify by keywords around quotes
            # fallback: source, regex, replacement by order
            mapping = []
            for key in keys:
                lk = key.lower()
                if "source" in lk:
                    mapping.insert(0, key)
            # use defaults
            for i, key in enumerate(keys):
                if key not in out and i < len(sig.quoted):
                    out.setdefault(key, sig.quoted[i])
        # special case: "replace digits with '#'" => regex \d
        has_regex_key = any("regex" in k.lower() for k in props.keys())
        if "digit" in sig.lower and has_regex_key:
            for key in props.keys():
                if "regex" in key.lower():
                    out.setdefault(key, "\\d")
        if "whitespace" in sig.lower:
            for key in props.keys():
                if "regex" in key.lower():
                    out.setdefault(key, "\\s+")

    # generic fill
    num_idx = 0
    str_idx = 0
    for key, schema in props.items():
        if key in out:
            continue
        stype = "string"
        if isinstance(schema, dict):
            stype = str(schema.get("type", "string")).lower()
        elif isinstance(schema, str):
            stype = schema.lower()

        if stype in ("number", "float", "integer", "int"):
            # pick next unused number
            while num_idx < len(sig.numbers) and num_idx in used_nums:
                num_idx += 1
            if num_idx < len(sig.numbers):
                val = sig.numbers[num_idx]
                used_nums.add(num_idx)
                num_idx += 1
                if stype in ("integer", "int"):
                    out[key] = int(val)
                else:
                    out[key] = val
        elif stype in ("boolean", "bool"):
            # use prompt hints
            if sig.has_bool_false and not sig.has_bool_true:
                out[key] = False
            elif sig.has_bool_true and not sig.has_bool_false:
                out[key] = True
            elif "active true" in sig.lower or "is active" in sig.lower:
                out[key] = True
            elif "active false" in sig.lower or "inactive" in sig.lower:
                out[key] = False
        elif stype == "string":
            # prefer quoted strings not used
            if str_idx < len(sig.quoted):
                out[key] = sig.quoted[str_idx]
                str_idx += 1
            else:
                # try to extract name-like value from common patterns
                m = re.search(
                    r"(?:named?|name is|for name|greet)\s+"
                    r"['\"]?([A-Za-zÀ-ÿ0-9_\- ]+)['\"]?",
                    prompt,
                    re.IGNORECASE,
                )
                if m and key.lower() in ("name", "first_name", "first", "text", "s"):
                    candidate = m.group(1).strip().rstrip(".!?")
                    # avoid swallowing too much
                    if 0 < len(candidate) <= 40:
                        out[key] = candidate

    # specific cleanup for greet/name
    if name == "fn_greet" and "name" in props and "name" not in out:
        m = re.search(r"greet\s+(.+)$", sig.lower.strip(), re.IGNORECASE)
        if m:
            # use original casing slice
            raw = prompt[m.start(1):].strip().rstrip(".!?")
            raw = raw.strip("'\"")
            if raw:
                out["name"] = raw

    # full name split
    if "full_name" in name or "make_full_name" in name:
        if "first_name" in props and "last_name" in props:
            if "first_name" not in out or "last_name" not in out:
                m = re.search(
                    r"first(?: name)?\s*[:=]?\s*'?([A-Za-zÀ-ÿ]+)'?.*"
                    r"last(?: name)?\s*[:=]?\s*'?([A-Za-zÀ-ÿ]+)'?",
                    prompt,
                    re.IGNORECASE,
                )
                if m:
                    out.setdefault("first_name", m.group(1))
                    out.setdefault("last_name", m.group(2))
                else:
                    m2 = re.search(
                        r"from\s+first\s+name\s+'([^']+)'\s+and\s+"
                        r"last\s+name\s+'([^']+)'",
                        prompt,
                        re.IGNORECASE,
                    )
                    if m2:
                        out.setdefault("first_name", m2.group(1))
                        out.setdefault("last_name", m2.group(2))

    # format_user: age
    if "format_user" in name:
        for key, schema in props.items():
            st = ""
            if isinstance(schema, dict):
                st = str(schema.get("type", "")).lower()
            if st in ("integer", "int") and key not in out and sig.integers:
                out[key] = sig.integers[0]
        if "active" in props and "active" not in out:
            if "active true" in sig.lower:
                out["active"] = True
            elif "active false" in sig.lower:
                out["active"] = False

    return out
