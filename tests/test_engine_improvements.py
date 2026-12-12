from __future__ import annotations

from pathlib import Path

from src.engine import ConstrainedEngine
from src.models import FunctionDef, PromptDef


class FakeTokenizer:
    def __init__(self) -> None:
        chars = (
            ["<pad>"]
            + list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
            + list("0123456789")
            + list(" {}[]\":,._+-/\\\n!?'%")
        )
        seen: set[str] = set()
        vocab: list[str] = []
        for ch in chars:
            if ch not in seen:
                seen.add(ch)
                vocab.append(ch)
        self.vocab = vocab
        self.id_to_tok = {i: t for i, t in enumerate(vocab)}
        self.tok_to_id = {t: i for i, t in enumerate(vocab)}

    def encode(self, text: str) -> list[int]:
        unk = self.tok_to_id.get(" ", 0)
        return [self.tok_to_id.get(ch, unk) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_tok.get(i, "") for i in ids)


class DumbSLM:
    """Model that prefers generic chars; heuristics should still win."""

    def __init__(self, tokenizer: FakeTokenizer) -> None:
        self.tokenizer = tokenizer

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        logits = [-1.0] * len(self.tokenizer.vocab)
        for ch, score in [("f", 5.0), ("n", 4.0), ("_", 3.0), ("a", 2.0)]:
            tid = self.tokenizer.tok_to_id.get(ch)
            if tid is not None:
                logits[tid] = score
        return logits

    def get_path_to_tokenizer_file(self) -> str:
        return ""

    def get_path_to_vocab_file(self) -> str:
        return ""

    def get_path_to_merges_file(self) -> str:
        return ""


def _defs() -> list[FunctionDef]:
    return [
        FunctionDef(
            name="fn_greet",
            description="Greet a user by name",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        ),
        FunctionDef(
            name="fn_format_user",
            description="Format user info",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                    "active": {"type": "boolean"},
                },
                "required": ["name", "age", "active"],
            },
        ),
        FunctionDef(
            name="fn_calculate_discount",
            description="Calculate discounted price",
            parameters={
                "type": "object",
                "properties": {
                    "price": {"type": "number"},
                    "discount_percent": {"type": "number"},
                },
                "required": ["price", "discount_percent"],
            },
        ),
        FunctionDef(
            name="fn_repeat_string",
            description="Repeat a string N times",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "times": {"type": "integer"},
                },
                "required": ["text", "times"],
            },
        ),
    ]


def _run(defs, prompt, tmp_path: Path):
    tok = FakeTokenizer()
    slm = DumbSLM(tok)
    engine = ConstrainedEngine(
        slm=slm,  # type: ignore[arg-type]
        functions=defs,
        prompts=[PromptDef(prompt=prompt)],
        output_path=tmp_path / "out.json",
        tokenizer=tok,  # type: ignore[arg-type]
        model_name="fake",
        max_retries=2,
        best_of_n=2,
        use_heuristics=True,
    )
    return engine.run()[0]


def test_heuristics_pick_correct_function_and_args(tmp_path: Path):
    res = _run(_defs(), "Greet Alice.", tmp_path)
    assert res["name"] == "fn_greet"
    assert res["parameters"]["name"] == "Alice"


def test_hints_extract_discount_numbers(tmp_path: Path):
    res = _run(_defs(), "Apply a 50% discount to a price of 99.99.", tmp_path)
    assert res["name"] == "fn_calculate_discount"
    assert res["parameters"]["price"] == 99.99
    assert res["parameters"]["discount_percent"] == 50.0
    assert res["result"] == 49.995


def test_hints_extract_repeat_args(tmp_path: Path):
    res = _run(_defs(), "Repeat '-' 10 times.", tmp_path)
    assert res["name"] == "fn_repeat_string"
    assert res["parameters"]["text"] == "-"
    assert res["parameters"]["times"] == 10
    assert res["result"] == "----------"
