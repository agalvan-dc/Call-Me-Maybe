from __future__ import annotations

from pathlib import Path

from src.engine import ConstrainedEngine
from src.models import FunctionDef, PromptDef


class FakeTokenizer:
    """Simple char-level tokenizer for deterministic tests."""

    def __init__(self) -> None:
        chars = (
            ["<pad>"]
            + list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
            + list("0123456789")
            + list(' {}[]":,._+-/\\\n')
        )
        # unique while preserving order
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
        ids: list[int] = []
        for ch in text:
            if ch in self.tok_to_id:
                ids.append(self.tok_to_id[ch])
            else:
                # unknown -> space
                ids.append(self.tok_to_id.get(" ", 0))
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_tok.get(i, "") for i in ids)


class FakeSLM:
    """Fake model that prefers tokens matching a scripted target string."""

    def __init__(self, tokenizer: FakeTokenizer, target: str) -> None:
        self.tokenizer = tokenizer
        self.target = target
        self.calls = 0

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        # Determine what has been generated so far by looking at the tail.
        text = self.tokenizer.decode(input_ids)
        # Find where generated answer starts (last '{' of object).
        # We want the model to complete toward `target`.
        # Pick next char of target matching current suffix.
        # Heuristic: next char in target after longest prefix match.
        generated = ""
        marker = '{"name":"'
        pos = text.rfind(marker)
        if pos != -1:
            generated = text[pos:]
        # next expected char
        next_char = "}"
        target = self.target
        if generated.startswith(target[:len(generated)]):
            if len(generated) < len(target):
                next_char = target[len(generated)]
            else:
                next_char = "}"
        else:
            # fallback: try to find best progress
            for i in range(min(len(generated), len(target)), -1, -1):
                if target.startswith(generated[:i]):
                    if i < len(target):
                        next_char = target[i]
                    break
        logits = [-10.0] * len(self.tokenizer.vocab)
        # boost the desired char
        tid = self.tokenizer.tok_to_id.get(next_char)
        if tid is not None:
            logits[tid] = 10.0
        # also mildly boost digits/spaces as fallback
        for ch in " 0123456789":
            tid2 = self.tokenizer.tok_to_id.get(ch)
            if tid2 is not None and logits[tid2] < 0:
                logits[tid2] = -5.0
        self.calls += 1
        return logits

    # Unused by engine when tokenizer is injected, but kept for completeness.
    def get_path_to_tokenizer_file(self) -> str:
        return ""

    def get_path_to_vocab_file(self) -> str:
        return ""

    def get_path_to_merges_file(self) -> str:
        return ""


def test_engine_generates_valid_call(tmp_path: Path) -> None:
    tokenizer = FakeTokenizer()
    target = '{"name":"fn_add_numbers","parameters":{"a":2,"b":3}}'
    slm = FakeSLM(tokenizer, target)

    functions = [
        FunctionDef(
            name="fn_add_numbers",
            description="Add two numbers together and return their sum.",
            parameters={"a": {"type": "number"}, "b": {"type": "number"}},
            returns={"type": "number"},
        ),
        FunctionDef(
            name="fn_greet",
            description="Generate a greeting message for a person by name.",
            parameters={"name": {"type": "string"}},
            returns={"type": "string"},
        ),
    ]
    prompts = [PromptDef(prompt="What is the sum of 2 and 3?")]
    out = tmp_path / "out.json"

    engine = ConstrainedEngine(
        slm=slm,  # type: ignore[arg-type]
        functions=functions,
        prompts=prompts,
        output_path=out,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        model_name="fake-model",
    )
    results = engine.run()

    assert len(results) == 1
    assert results[0]["name"] == "fn_add_numbers"
    assert results[0]["parameters"]["a"] == 2
    assert results[0]["parameters"]["b"] == 3
    assert out.exists()
