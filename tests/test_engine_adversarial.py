from __future__ import annotations

import json
from pathlib import Path

from src.engine import ConstrainedEngine
from src.models import FunctionDef, PromptDef


class CharTokenizer:
    def __init__(self) -> None:
        chars = (
            ["<pad>"]
            + list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
            + list("0123456789")
            + list(" {}[]\":,._+-/\\\n!?'")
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
        return [self.tok_to_id.get(ch, self.tok_to_id.get(" ", 0)) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_tok.get(i, "") for i in ids)


class BadSLM:
    """Model that tries to push invalid tokens (letters) everywhere."""

    def __init__(self, tokenizer: CharTokenizer) -> None:
        self.tokenizer = tokenizer

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        logits = [-1.0] * len(self.tokenizer.vocab)
        # strongly prefer 'x' (bad for names/numbers/json structure most of the time)
        x = self.tokenizer.tok_to_id.get("x")
        if x is not None:
            logits[x] = 100.0
        # also boost 'z' and letters
        for ch in "yzq":
            tid = self.tokenizer.tok_to_id.get(ch)
            if tid is not None:
                logits[tid] = 50.0
        return logits

    def get_path_to_tokenizer_file(self) -> str:
        return ""

    def get_path_to_vocab_file(self) -> str:
        return ""

    def get_path_to_merges_file(self) -> str:
        return ""


def test_engine_resists_bad_logits(tmp_path: Path) -> None:
    tokenizer = CharTokenizer()
    slm = BadSLM(tokenizer)
    functions = [
        FunctionDef(name="fn_add_numbers", description="add", parameters={"a": {"type": "number"}, "b": {"type": "number"}}, returns={"type": "number"}),
        FunctionDef(name="fn_greet", description="greet", parameters={"name": {"type": "string"}}, returns={"type": "string"}),
    ]
    prompts = [PromptDef(prompt="What is the sum of 20 and 22?")]
    out = tmp_path / "out.json"

    engine = ConstrainedEngine(
        slm=slm,  # type: ignore[arg-type]
        functions=functions,
        prompts=prompts,
        output_path=out,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        model_name="bad-fake",
    )
    results = engine.run()

    assert len(results) == 1
    r = results[0]
    # Must be valid schema-respecting output
    assert r["name"] in {"fn_add_numbers", "fn_greet"}
    assert "parameters" in r
    assert isinstance(r["parameters"], dict)
    # output file must be valid JSON
    saved = json.loads(out.read_text())
    assert saved == results


def test_engine_multiple_prompts_adversarial(tmp_path: Path) -> None:
    tokenizer = CharTokenizer()
    slm = BadSLM(tokenizer)
    functions = [
        FunctionDef(name="fn_add_numbers", description="add", parameters={"a": {"type": "number"}, "b": {"type": "number"}}, returns={"type": "number"}),
    ]
    prompts = [
        PromptDef(prompt="sum 1 2"),
        PromptDef(prompt="sum 3 4"),
        PromptDef(prompt="sum 5 6"),
    ]
    out = tmp_path / "out.json"
    engine = ConstrainedEngine(
        slm=slm,  # type: ignore[arg-type]
        functions=functions,
        prompts=prompts,
        output_path=out,
        tokenizer=tokenizer,  # type: ignore[arg-type]
    )
    results = engine.run()
    assert len(results) == 3
    for r in results:
        assert r["name"] == "fn_add_numbers"
        assert "a" in r["parameters"]
        assert "b" in r["parameters"]
        # values must be numbers (int/float)
        assert isinstance(r["parameters"]["a"], (int, float))
        assert isinstance(r["parameters"]["b"], (int, float))
