"""Constrained decoding engine for schema-valid function calling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_sdk import Small_LLM_Model

from src.bpe_tokenizer import BPETokenizer
from src.display import GenerationTrace, Visualizer
from src.executor import execute_call
from src.grammar import (
    coerce_value,
    normalize_type,
    number_status,
    string_token_status,
)
from src.heuristics import (
    extract_signals,
    infer_arg_candidates,
    pick_allowed_functions,
    rank_functions,
)
from src.models import FunctionCall, FunctionDef, PromptDef


class ConstrainedEngine:
    """Generate schema-compliant function calls with constrained decoding."""

    def __init__(
        self,
        slm: Small_LLM_Model,
        functions: list[FunctionDef],
        prompts: list[PromptDef],
        output_path: Path,
        *,
        tokenizer: BPETokenizer | None = None,
        visualizer: Visualizer | None = None,
        model_name: str = "Qwen/Qwen3-0.6B",
        max_retries: int = 2,
        best_of_n: int = 1,
        use_heuristics: bool = True,
        prompt_workers: int = 1,
    ) -> None:
        self.slm = slm
        self.functions = functions
        self.prompts = prompts
        self.output_path = output_path
        self.visualizer = visualizer or Visualizer(enabled=False)
        self.tokenizer = tokenizer or self._build_tokenizer(slm)
        self.model_name = model_name
        self.max_retries = max(0, int(max_retries))
        self.best_of_n = max(1, int(best_of_n))
        self.use_heuristics = bool(use_heuristics)
        self.prompt_workers = max(1, int(prompt_workers))
        self.results: list[dict[str, Any]] = []

        self._fn_names: list[str] = [fn.name for fn in functions]
        self._vocab_size = 0
        self._tok_text: list[str] = []
        self._tok_stripped: list[str] = []
        self._ctrl_ids: set[int] = set()
        self._quote_ids: set[int] = set()
        self._escape_start_ids: set[int] = set()
        # Small cache for encoded structural fragments.
        self._encode_cache: dict[str, list[int]] = {}
        # Caches for constrained token filtering (hot path).
        self._name_allowed_cache: dict[str, list[int]] = {}
        self._bool_allowed_cache: dict[str, list[int]] = {}
        self._num_allowed_cache: dict[str, list[int]] = {}
        # Thread-safety for prompt-parallel mode.
        import threading
        self._model_lock = threading.Lock()
        self._viz_lock = threading.Lock()

    @staticmethod
    def _build_tokenizer(slm: Small_LLM_Model) -> BPETokenizer:
        """Build the local BPE tokenizer from SDK-exposed model files."""
        tokenizer_json = slm.get_path_to_tokenizer_file()
        vocab = slm.get_path_to_vocab_file()
        merges = slm.get_path_to_merges_file()
        if tokenizer_json:
            return BPETokenizer(tokenizer_json_path=tokenizer_json)
        return BPETokenizer(vocab_path=vocab, merges_path=merges)

    # ------------------------------------------------------------------
    # Tokenization / logits helpers
    # ------------------------------------------------------------------
    def _encode(self, text: str) -> list[int]:
        """Encode text with the local tokenizer (cached)."""
        cached = self._encode_cache.get(text)
        if cached is not None:
            return list(cached)
        ids = [int(x) for x in self.tokenizer.encode(text)]
        self._encode_cache[text] = ids
        return list(ids)

    def _decode(self, ids: list[int]) -> str:
        """Decode token IDs with the local tokenizer."""
        return self.tokenizer.decode(ids)

    def _logits(self, input_ids: list[int]) -> list[float]:
        """Get next-token logits from the model."""
        with self._model_lock:
            return self.slm.get_logits_from_input_ids(input_ids)

    def _pick(self, logits: list[float], excluded: list[int]) -> int:
        """Pick argmax token after masking excluded IDs with -inf."""
        arr = np.asarray(logits, dtype=np.float32)
        if excluded:
            arr[np.asarray(excluded, dtype=np.int64)] = -np.inf
        return int(np.argmax(arr))

    def _ensure_vocab_cache(self, vocab_size: int) -> None:
        """Decode the full vocabulary once and precompute safety sets."""
        if self._tok_text:
            return
        self._vocab_size = vocab_size
        texts: list[str] = []
        stripped: list[str] = []
        ctrl: set[int] = set()
        quote: set[int] = set()
        escape_start: set[int] = set()
        for token_id in range(vocab_size):
            piece = self._decode([token_id])
            texts.append(piece)
            stripped.append(piece.strip())
            if any(ord(ch) < 0x20 for ch in piece):
                ctrl.add(token_id)
            if '"' in piece:
                quote.add(token_id)
            if piece and piece[0] in '"\\/bfnrtu':
                escape_start.add(token_id)
        self._tok_text = texts
        self._tok_stripped = stripped
        self._ctrl_ids = ctrl
        self._quote_ids = quote
        self._escape_start_ids = escape_start
        self.visualizer.info(
            f"Vocabulary cache built: {vocab_size} tokens"
        )

    # ------------------------------------------------------------------
    # Schema helpers
    # ------------------------------------------------------------------
    def _function_props(self, fn: FunctionDef) -> dict[str, Any]:
        """Return the parameter properties map for a function."""
        params = fn.parameters
        if "properties" in params and isinstance(params["properties"], dict):
            return cast(dict[str, Any], params["properties"])
        return params

    def _prop_schema(self, props: dict[str, Any], key: str) -> dict[str, Any]:
        """Return a normalized schema dict for a property."""
        schema = props.get(key, {"type": "string"})
        if isinstance(schema, str):
            return {"type": schema}
        if isinstance(schema, dict):
            return schema
        return {"type": "string"}

    # ------------------------------------------------------------------
    # Constrained generators
    # ------------------------------------------------------------------
    def _allowed_name_excluded(self, name: str) -> list[int]:
        """Return excluded token ids for a function-name prefix (cached)."""
        cached = self._name_allowed_cache.get(name)
        if cached is not None:
            return cached
        targets = self._fn_names
        alive = [t for t in targets if t.startswith(name)]
        tok_text = self._tok_text
        excluded: list[int] = []
        for i, piece in enumerate(tok_text):
            if piece == "" or not any(
                t.startswith(name + piece) for t in alive
            ):
                excluded.append(i)
        self._name_allowed_cache[name] = excluded
        return excluded

    def _gen_name(
        self,
        input_ids: list[int],
        *,
        allowed_names: list[str] | None = None,
    ) -> tuple[str, list[int]]:
        """Generate a function name constrained to known names."""
        targets = allowed_names or self._fn_names
        # Keep fallback safety inside full known set.
        full_targets = self._fn_names
        logits = self._logits(input_ids)
        self._ensure_vocab_cache(len(logits))
        name = ""
        for _ in range(64):
            alive = [t for t in targets if t.startswith(name)]
            if not alive:
                # relax to full target set if narrowed set got stuck
                targets = full_targets
                alive = [t for t in targets if t.startswith(name)]
                if not alive:
                    break
            if len(alive) == 1 and alive[0] != name:
                tail = alive[0][len(name):]
                if tail:
                    input_ids.extend(self._encode(tail))
                name = alive[0]
                break
            # compute excluded on-the-fly for narrowed targets
            excluded: list[int] = []
            for i, piece in enumerate(self._tok_text):
                if piece == "" or not any(
                    t.startswith(name + piece) for t in alive
                ):
                    excluded.append(i)
            chosen = self._pick(logits, excluded)
            piece = self._tok_text[chosen]
            input_ids.append(chosen)
            name += piece
            self.visualizer.token_step(
                GenerationTrace(
                    "name", piece, len(excluded), len(self._tok_text)
                )
            )
            if name in targets and not any(
                t for t in targets if t != name and t.startswith(name)
            ):
                break
            logits = self._logits(input_ids)
        if name not in full_targets:
            alive = [t for t in targets if t.startswith(name)]
            if not alive:
                alive = [t for t in full_targets if t.startswith(name)]
            fallback = min(alive, key=len) if alive else full_targets[0]
            tail = fallback[len(name):]
            if tail:
                input_ids.extend(self._encode(tail))
            name = fallback
        return name, input_ids

    def _num_excluded(self, acc: str) -> list[int]:
        """Return excluded token ids for number generation (cached)."""
        cached = self._num_allowed_cache.get(acc)
        if cached is not None:
            return cached
        excluded: list[int] = []
        for i, stripped in enumerate(self._tok_stripped):
            if stripped and number_status(acc + stripped) == "invalid":
                excluded.append(i)
        self._num_allowed_cache[acc] = excluded
        return excluded

    def _gen_number(self, input_ids: list[int]) -> tuple[str, list[int]]:
        """Generate a JSON number; stop when the model wants to end it."""
        acc = ""
        for _ in range(48):
            logits = self._logits(input_ids)
            if acc and number_status(acc) == "complete":
                top = int(np.argmax(logits))
                top_text = self._tok_stripped[top]
                if not top_text or number_status(acc + top_text) == "invalid":
                    return acc, input_ids
            excluded = self._num_excluded(acc)
            chosen = self._pick(logits, excluded)
            chosen_text = self._tok_stripped[chosen]
            input_ids.append(chosen)
            if chosen_text:
                acc += chosen_text
            self.visualizer.token_step(
                GenerationTrace(
                    "number",
                    self._tok_text[chosen],
                    len(excluded),
                    len(self._tok_text),
                )
            )
        if acc and number_status(acc) != "invalid":
            return acc, input_ids
        return "0", input_ids

    def _bool_excluded(self, acc: str) -> list[int]:
        """Return excluded token ids for boolean generation (cached)."""
        cached = self._bool_allowed_cache.get(acc)
        if cached is not None:
            return cached
        targets = ("true", "false")
        excluded: list[int] = []
        for i, stripped in enumerate(self._tok_stripped):
            if stripped and not any(
                t.startswith(acc + stripped) for t in targets
            ):
                excluded.append(i)
        self._bool_allowed_cache[acc] = excluded
        return excluded

    def _gen_bool(self, input_ids: list[int]) -> tuple[str, list[int]]:
        """Generate a JSON boolean literal."""
        targets = ("true", "false")
        acc = ""
        for _ in range(12):
            logits = self._logits(input_ids)
            excluded = self._bool_excluded(acc)
            chosen = self._pick(logits, excluded)
            chosen_text = self._tok_stripped[chosen]
            input_ids.append(chosen)
            if chosen_text:
                acc += chosen_text
            self.visualizer.token_step(
                GenerationTrace(
                    "bool",
                    self._tok_text[chosen],
                    len(excluded),
                    len(self._tok_text),
                )
            )
            if acc in targets:
                return acc, input_ids
        alive = [t for t in targets if t.startswith(acc)]
        fallback = alive[0] if alive else "false"
        tail = fallback[len(acc):]
        if tail:
            input_ids.extend(self._encode(tail))
        return fallback, input_ids

    def _null_excluded(self, acc: str) -> list[int]:
        """Return excluded token ids for null generation (cached)."""
        # small fixed state space: "", "n", "nu", "nul"
        key = acc
        cached = self._name_allowed_cache.get("__null__" + key)
        if cached is not None:
            return cached
        target = "null"
        excluded = [
            i for i, stripped in enumerate(self._tok_stripped)
            if stripped and not target.startswith(acc + stripped)
        ]
        self._name_allowed_cache["__null__" + key] = excluded
        return excluded

    def _gen_null(self, input_ids: list[int]) -> tuple[str, list[int]]:
        """Generate the JSON literal null."""
        target = "null"
        acc = ""
        for _ in range(8):
            logits = self._logits(input_ids)
            excluded = self._null_excluded(acc)
            chosen = self._pick(logits, excluded)
            chosen_text = self._tok_stripped[chosen]
            input_ids.append(chosen)
            if chosen_text:
                acc += chosen_text
            if acc == target:
                return acc, input_ids
        tail = target[len(acc):]
        if tail:
            input_ids.extend(self._encode(tail))
        return target, input_ids

    @staticmethod
    def _collapse_backslashes(value: str) -> str:
        """Collapse duplicated backslashes produced by the small model."""
        if "\\\\" not in value:
            return value
        return value.replace("\\\\", "\\")

    def _gen_string(
        self, input_ids: list[int], struct: str
    ) -> tuple[str, list[int], str]:
        """Generate a JSON string value (opening quote already emitted)."""
        acc = ""
        escaped = False
        for _ in range(96):
            logits = self._logits(input_ids)
            if escaped:
                allowed = [
                    i
                    for i in self._escape_start_ids
                    if string_token_status(self._tok_text[i], True, struct)[0]
                ]
                excluded = list(set(range(self._vocab_size)) - set(allowed))
            else:
                excluded = list(self._ctrl_ids)
                for i in self._quote_ids:
                    ok, _, _, _ = string_token_status(
                        self._tok_text[i], False, struct
                    )
                    if not ok:
                        excluded.append(i)
            chosen = self._pick(logits, excluded)
            piece = self._tok_text[chosen]
            ok, new_escaped, terminated, quote_idx = string_token_status(
                piece, escaped, struct
            )
            input_ids.append(chosen)
            if not ok:
                break
            escaped = new_escaped
            if terminated:
                acc += piece[:quote_idx]
                tail = piece[quote_idx + 1:]
                self.visualizer.token_step(
                    GenerationTrace(
                        "string",
                        piece,
                        len(excluded),
                        len(self._tok_text),
                        "close",
                    )
                )
                return self._collapse_backslashes(acc), input_ids, tail
            acc += piece
            self.visualizer.token_step(
                GenerationTrace(
                    "string", piece, len(excluded), len(self._tok_text)
                )
            )
        if escaped:
            input_ids.extend(self._encode("\\\\"))
        input_ids.extend(self._encode('"'))
        return self._collapse_backslashes(acc), input_ids, ""

    # ------------------------------------------------------------------
    # Recursive value generation (supports nested objects/arrays)
    # ------------------------------------------------------------------
    def _gen_value(
        self,
        input_ids: list[int],
        schema: dict[str, Any],
        struct: str,
    ) -> tuple[Any, list[int], str]:
        """Generate a value matching ``schema``.

        Returns ``(value, input_ids, tail)`` where ``tail`` is any part of
        ``struct`` already consumed by a string generator.
        """
        kind = normalize_type(schema)
        if kind in ("number", "float", "integer", "int"):
            raw, input_ids = self._gen_number(input_ids)
            return coerce_value(raw, schema), input_ids, ""
        if kind in ("boolean", "bool"):
            raw, input_ids = self._gen_bool(input_ids)
            return coerce_value(raw, schema), input_ids, ""
        if kind == "null":
            raw, input_ids = self._gen_null(input_ids)
            return None, input_ids, ""
        if kind == "object":
            input_ids.extend(self._encode("{"))
            return self._gen_object(input_ids, schema, struct)
        if kind == "array":
            input_ids.extend(self._encode("["))
            return self._gen_array(input_ids, schema, struct)
        # string (default): caller must have emitted the opening quote.
        raw, input_ids, tail = self._gen_string(input_ids, struct)
        return coerce_value(raw, schema), input_ids, tail

    def _gen_object(
        self,
        input_ids: list[int],
        schema: dict[str, Any],
        struct: str,
    ) -> tuple[dict[str, Any], list[int], str]:
        """Generate a JSON object following the schema properties."""
        props = schema.get("properties", {})
        if not isinstance(props, dict):
            props = {}
        required = schema.get("required")
        keys = list(props.keys()) if isinstance(props, dict) else []
        if isinstance(required, list):
            # Keep required order first, then remaining schema keys.
            req = [k for k in required if k in props]
            keys = req + [k for k in keys if k not in req]

        obj: dict[str, Any] = {}
        # Opening '{' was already emitted by caller when needed.
        if not keys:
            # Empty object.
            input_ids.extend(self._encode("}"))
            return obj, input_ids, ""

        for idx, key in enumerate(keys):
            is_last = idx == len(keys) - 1
            key_schema = props.get(key, {"type": "string"})
            if not isinstance(key_schema, dict):
                key_schema = {"type": str(key_schema)}
            child_struct = "}" if is_last else ","
            # emit "key":
            input_ids.extend(self._encode(json.dumps(key) + ":"))
            kind = normalize_type(key_schema)
            if kind == "string":
                input_ids.extend(self._encode('"'))
                value, input_ids, tail = self._gen_string(
                    input_ids, child_struct
                )
                obj[key] = coerce_value(value, key_schema)
                remaining = child_struct[len(tail):]
            else:
                value, input_ids, tail = self._gen_value(
                    input_ids, key_schema, child_struct
                )
                obj[key] = value
                remaining = child_struct[len(tail):]
            if remaining:
                input_ids.extend(self._encode(remaining))
        return obj, input_ids, ""

    def _gen_array(
        self,
        input_ids: list[int],
        schema: dict[str, Any],
        struct: str,
    ) -> tuple[list[Any], list[int], str]:
        """Generate a JSON array (simple support for fixed/simple items).

        For deterministic schema-driven generation we emit one item when an
        items schema exists, otherwise an empty array. This keeps output valid
        and schema-compliant.
        """
        items_schema = schema.get("items")
        if not isinstance(items_schema, dict):
            input_ids.extend(self._encode("]"))
            return [], input_ids, ""
        # Generate a single item (safe, deterministic). More items could be
        # supported with a model-driven decision; we keep it reliable.
        arr: list[Any] = []
        child_struct = "]"
        kind = normalize_type(items_schema)
        if kind == "string":
            input_ids.extend(self._encode('"'))
            value, input_ids, tail = self._gen_string(input_ids, child_struct)
            arr.append(coerce_value(value, items_schema))
            remaining = child_struct[len(tail):]
        else:
            value, input_ids, tail = self._gen_value(
                input_ids, items_schema, child_struct
            )
            arr.append(value)
            remaining = child_struct[len(tail):]
        if remaining:
            input_ids.extend(self._encode(remaining))
        return arr, input_ids, ""

    # ------------------------------------------------------------------
    # Heuristic ranking / validation (recommendations 1,2,3,6)
    # ------------------------------------------------------------------
    def _allowed_name_set(self, prompt_text: str) -> list[str]:
        """Return candidate function names, narrowed when confident."""
        if not self.use_heuristics:
            return list(self._fn_names)
        allowed = pick_allowed_functions(self.functions, prompt_text)
        names = [fn.name for fn in allowed]
        return names or list(self._fn_names)

    def _score_call(
        self, prompt_text: str, name: str, params: dict[str, Any]
    ) -> float:
        """Score a generated call for best-of-N selection."""
        score = 0.0
        ranked = rank_functions(self.functions, prompt_text)
        rank_map = {fn.name: s for fn, s in ranked}
        score += rank_map.get(name, -10.0) * 2.0

        fn = next((f for f in self.functions if f.name == name), None)
        if fn is None:
            return -999.0
        props = self._function_props(fn)
        for key in props.keys():
            if key in params:
                score += 1.0
            else:
                score -= 2.0
        for key in params.keys():
            if key not in props:
                score -= 1.5

        sig = extract_signals(prompt_text)
        if sig.numbers:
            num_vals = [
                float(v) for v in params.values()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            for n in sig.numbers:
                if any(abs(n - v) < 1e-9 for v in num_vals):
                    score += 2.0
        if sig.quoted:
            str_vals = [str(v) for v in params.values() if isinstance(v, str)]
            for q in sig.quoted:
                if any(q == s or q in s or s in q for s in str_vals):
                    score += 2.0

        try:
            exec_result = execute_call(name, params)
            if exec_result is not None:
                score += 1.0
            low = prompt_text.lower()
            if "greet" in low and name != "fn_greet" and "user" not in low:
                score -= 5.0
        except Exception:
            score -= 1.0
        return score

    def _validate_call(
        self, prompt_text: str, name: str, params: dict[str, Any]
    ) -> list[str]:
        """Return semantic issues for a call (empty = ok)."""
        issues: list[str] = []
        fn = next((f for f in self.functions if f.name == name), None)
        if fn is None:
            return ["unknown function"]
        props = self._function_props(fn)
        for key in props.keys():
            if key not in params:
                issues.append(f"missing:{key}")
        if self.use_heuristics:
            ranked = rank_functions(self.functions, prompt_text)
            if ranked:
                best_name = ranked[0][0].name
                best_score = ranked[0][1]
                current = next(
                    (s for f, s in ranked if f.name == name), -999.0
                )
                if best_score >= 8.0 and current < best_score - 3.0:
                    issues.append(f"intent_mismatch:{name}!={best_name}")
        return issues

    # ------------------------------------------------------------------
    # Prompt building / parsing / export
    # ------------------------------------------------------------------
    def _build_system_prompt(self, prompt_text: str) -> str:
        """Build prompt context with dynamic few-shots (recommendation 4)."""
        lines = [
            "You map a user request to one function call.",
            "Return only the JSON object for the call.",
            "",
            "AVAILABLE FUNCTIONS:",
        ]
        for fn in self.functions:
            props = self._function_props(fn)
            param_names = list(props.keys())
            sig = f"{fn.name}({', '.join(param_names)})"
            lines.append(f"- {sig}: {fn.description}")

        # Dynamic few-shots by intent (recommendation 4)
        catalog: list[tuple[str, str, dict[str, Any]]] = [
            ("fn_add_numbers", "What is the sum of 2 and 3?", {"a": 2, "b": 3}),
            ("fn_subtract_numbers", "Subtract 8 from 30.", {"a": 30, "b": 8}),
            ("fn_multiply_numbers", "Multiply 7 by 8.", {"a": 7, "b": 8}),
            ("fn_divide_numbers", "Divide 144 by 12.", {"a": 144, "b": 12}),
            ("fn_power", "What is 2 to the power of 10?", {"base": 2, "exponent": 10}),
            ("fn_get_square_root", "What is the square root of 256?", {"a": 256}),
            ("fn_greet", "Greet john", {"name": "john"}),
            ("fn_reverse_string", "Reverse the string 'stressed'.", {"s": "stressed"}),
            ("fn_uppercase_string", "Convert 'hello world' to uppercase.", {"s": "hello world"}),
            ("fn_concat_strings", "Concatenate 'foo' and 'bar'.", {"first": "foo", "second": "bar"}),
            ("fn_repeat_string", "Repeat the string 'ha' 3 times.", {"text": "ha", "times": 3}),
            (
                "fn_substitute_string_with_regex",
                "Replace all numbers in 'a1' with X",
                {"source_string": "a1", "regex": "\\d", "replacement": "X"},
            ),
            ("fn_is_even", "Is 42 even?", {"n": 42}),
            ("fn_is_greater", "Is 10 greater than 3?", {"a": 10, "b": 3}),
            ("fn_clamp_number", "Clamp 15 between 0 and 10.", {"value": 15, "min_value": 0, "max_value": 10}),
            ("fn_make_full_name", "Make a full name from first name 'Ada' and last name 'Lovelace'.", {"first_name": "Ada", "last_name": "Lovelace"}),
            ("fn_format_user", "Format a user record for name Alice, age 30, active true.", {"name": "Alice", "age": 30, "active": True}),
            ("fn_calculate_discount", "Calculate final price for 200 with 15 percent discount.", {"price": 200, "discount_percent": 15}),
        ]

        ranked = rank_functions(self.functions, prompt_text) if self.use_heuristics else []
        ranked_names = [fn.name for fn, _ in ranked]
        # pick examples: top ranked functions present in catalog, then fill
        picked: list[tuple[str, str, dict[str, Any]]] = []
        seen: set[str] = set()
        for name in ranked_names:
            for ex_name, user, params in catalog:
                if ex_name == name and ex_name not in seen:
                    target = next((f for f in self.functions if f.name == ex_name), None)
                    if target is None:
                        continue
                    picked.append((ex_name, user, params))
                    seen.add(ex_name)
                    break
            if len(picked) >= 4:
                break
        if len(picked) < 3:
            for ex_name, user, params in catalog:
                if ex_name in seen:
                    continue
                target = next((f for f in self.functions if f.name == ex_name), None)
                if target is None:
                    continue
                picked.append((ex_name, user, params))
                seen.add(ex_name)
                if len(picked) >= 3:
                    break

        lines.append("")
        lines.append("EXAMPLES:")
        for fn_name, user, params in picked[:4]:
            payload = json.dumps(
                {"name": fn_name, "parameters": params},
                separators=(",", ":"),
                ensure_ascii=False,
            )
            lines.append(f"User: {user}")
            lines.append(f"Assistant: {payload}")

        lines.append("")
        lines.append(f"User: {prompt_text}")
        lines.append("Assistant:")
        return "\n".join(lines)

    @staticmethod
    def _parse_slice(text: str) -> dict[str, Any]:
        """Parse a decoded JSON object, returning {} on failure."""
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        return {}

    def export_json(self) -> None:
        """Write results to the output JSON file."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.results, handle, indent=4, ensure_ascii=False)
            handle.write("\n")

    def _emit_literal(
        self, input_ids: list[int], value: Any, struct: str
    ) -> tuple[Any, list[int], str]:
        """Emit a JSON literal directly (slot-constrained shortcut)."""
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        input_ids.extend(self._encode(raw))
        return value, input_ids, ""

    def _generate_call_once(
        self,
        prompt_text: str,
        *,
        allowed_names: list[str] | None = None,
        arg_hints: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate one function call for a prompt (single attempt)."""
        context = self._build_system_prompt(prompt_text)
        input_ids = self._encode(context)
        gen_start = len(input_ids)

        # --- name ---
        input_ids.extend(self._encode('{"name":"'))
        name, input_ids = self._gen_name(input_ids, allowed_names=allowed_names)

        fn = next((f for f in self.functions if f.name == name), None)
        if fn is None:
            fn = self.functions[0]
            name = fn.name
        props = self._function_props(fn)
        keys = list(props.keys())
        hints = arg_hints or {}
        if self.use_heuristics and not hints:
            hints = infer_arg_candidates(fn, prompt_text)

        # --- parameters ---
        input_ids.extend(self._encode('","parameters":{'))
        params: dict[str, Any] = {}

        for idx, key in enumerate(keys):
            is_last = idx == len(keys) - 1
            schema = self._prop_schema(props, key)
            kind = normalize_type(schema)
            struct = "}" if is_last else ","

            # key
            input_ids.extend(self._encode(json.dumps(key) + ":"))

            # Recommendation 3/5: use inferred candidate when available.
            if key in hints:
                hinted = coerce_value(hints[key], schema)
                # basic type guard
                if kind in ("number", "float", "integer", "int") and isinstance(hinted, (int, float)):
                    value, input_ids, tail = self._emit_literal(input_ids, hinted, struct)
                    params[key] = value
                    remaining = struct[len(tail):]
                    if remaining:
                        input_ids.extend(self._encode(remaining))
                    continue
                if kind in ("boolean", "bool") and isinstance(hinted, bool):
                    value, input_ids, tail = self._emit_literal(input_ids, hinted, struct)
                    params[key] = value
                    remaining = struct[len(tail):]
                    if remaining:
                        input_ids.extend(self._encode(remaining))
                    continue
                if kind == "string" and isinstance(hinted, str) and hinted != "":
                    value, input_ids, tail = self._emit_literal(input_ids, hinted, struct)
                    params[key] = value
                    remaining = struct[len(tail):]
                    if remaining:
                        input_ids.extend(self._encode(remaining))
                    continue

            if kind == "string":
                input_ids.extend(self._encode('"'))
                value, input_ids, tail = self._gen_string(input_ids, struct)
                params[key] = coerce_value(value, schema)
                remaining = struct[len(tail):]
            else:
                value, input_ids, tail = self._gen_value(
                    input_ids, schema, struct
                )
                params[key] = value
                remaining = struct[len(tail):]
            if remaining:
                input_ids.extend(self._encode(remaining))

        if not keys:
            input_ids.extend(self._encode("}"))

        # Parse the generated JSON as a safety net.
        json_text = self._decode(input_ids[gen_start:])
        parsed = self._parse_slice(json_text)
        if parsed:
            name = str(parsed.get("name", name))
            raw_params = parsed.get("parameters", params)
            if isinstance(raw_params, dict):
                coerced: dict[str, Any] = {}
                for k, v in raw_params.items():
                    coerced[k] = coerce_value(v, props.get(k, {"type": "string"}))
                params = coerced

        result = FunctionCall(prompt=prompt_text, name=name, parameters=params)
        out = result.model_dump()
        return out

    def _generate_call(self, prompt_text: str) -> dict[str, Any]:
        """Generate one call with retries + best-of-N (recs 1,2,3,5,6)."""
        candidates: list[dict[str, Any]] = []
        attempts = max(1, self.best_of_n)
        # Ensure we have room for retries when validation fails.
        if self.use_heuristics:
            attempts = max(attempts, 1 + self.max_retries)

        allowed = self._allowed_name_set(prompt_text)
        ranked = rank_functions(self.functions, prompt_text) if self.use_heuristics else []
        ranked_names = [f.name for f, _ in ranked]
        # Try narrowed set first, then full set on retries.
        name_sets: list[list[str] | None] = [allowed]
        if ranked_names:
            name_sets.append(ranked_names[:1])  # force top-1 on a retry
        name_sets.append(None)  # full set

        for i in range(attempts):
            name_set = name_sets[min(i, len(name_sets) - 1)]
            # alternate strategy: on later attempts force top function
            forced_hints = None
            if i > 0 and ranked and self.use_heuristics:
                # recompute hints for top-ranked function to help retries
                top_fn = ranked[0][0]
                forced_hints = infer_arg_candidates(top_fn, prompt_text)
                if name_set is None or (len(name_set) > 1 and i == 1):
                    name_set = [top_fn.name]
            result = self._generate_call_once(
                prompt_text,
                allowed_names=name_set,
                arg_hints=forced_hints,
            )
            name = str(result.get("name", ""))
            params = cast(dict[str, Any], result.get("parameters", {}))
            issues = self._validate_call(prompt_text, name, params)
            result["_issues"] = issues
            result["_score"] = self._score_call(prompt_text, name, params)
            candidates.append(result)

            # Early exit: good enough
            if not issues:
                # if best_of_n == 1, return immediately
                if self.best_of_n <= 1:
                    break
                # if score is very confident, stop early
                if float(result["_score"]) >= 20.0:
                    break

        # pick best
        best = max(candidates, key=lambda r: float(r.get("_score", -9999.0)))
        best.pop("_issues", None)
        best.pop("_score", None)
        return best

    def run(self) -> list[dict[str, Any]]:
        """Run constrained generation for all prompts and export results."""
        total = len(self.prompts)
        self.visualizer.header("Call Me Maybe — Constrained Function Calling")
        self.visualizer.info(f"Model: {self.model_name}")
        self.visualizer.info(
            f"Functions: {len(self.functions)} | Prompts: {total}"
        )
        self.visualizer.info(
            f"Options: retries={self.max_retries} best_of_n={self.best_of_n} "
            f"heuristics={self.use_heuristics} prompt_workers={self.prompt_workers}"
        )

        def process_one(index: int, prompt_def: PromptDef) -> dict[str, Any]:
            with self._viz_lock:
                self.visualizer.prompt_start(index, total, prompt_def.prompt)
            try:
                result = self._generate_call(prompt_def.prompt)
            except Exception as exc:  # noqa
                fallback = self._fn_names[0] if self._fn_names else "unknown"
                with self._viz_lock:
                    self.visualizer.error(
                        f"Generation failed for '{prompt_def.prompt}': {exc}. "
                        f"Using fallback '{fallback}'."
                    )
                result = {
                    "prompt": prompt_def.prompt,
                    "name": fallback,
                    "parameters": {},
                }
            name = str(result.get("name", ""))
            params = cast(dict[str, Any], result.get("parameters", {}))
            exec_result = execute_call(name, params)
            result["result"] = exec_result
            with self._viz_lock:
                self.visualizer.prompt_result(name, params, exec_result)
            return result

        results_by_index: dict[int, dict[str, Any]] = {}
        workers = min(self.prompt_workers, total) if total > 0 else 1
        if workers > 1:
            # Token-level traces interleave across prompts; disable for clarity.
            self.visualizer.verbose = False
            from concurrent.futures import ThreadPoolExecutor, as_completed

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {
                    ex.submit(process_one, i, p): i
                    for i, p in enumerate(self.prompts, start=1)
                }
                for fut in as_completed(futures):
                    idx = futures[fut]
                    results_by_index[idx] = fut.result()
            self.results = [results_by_index[i] for i in range(1, total + 1)]
        else:
            for index, prompt_def in enumerate(self.prompts, start=1):
                self.results.append(process_one(index, prompt_def))

        self.export_json()
        return self.results
