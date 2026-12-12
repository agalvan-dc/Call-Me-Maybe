from __future__ import annotations

import json
from pathlib import Path

from src.engine import ConstrainedEngine
from src.models import FunctionDef, PromptDef


class FakeTokenizer:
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


class ScriptedSLM:
    """Fake model that tries to complete the current JSON toward a target."""

    def __init__(self, tokenizer: FakeTokenizer, targets_by_name: dict[str, str]) -> None:
        self.tokenizer = tokenizer
        self.targets_by_name = targets_by_name

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        text = self.tokenizer.decode(input_ids)

        # Find how much of each target has already been generated at the tail.
        best = next(iter(self.targets_by_name.values()))
        best_prefix = 0
        for name, t in self.targets_by_name.items():
            # longest suffix of text that is a prefix of t
            max_len = min(len(text), len(t))
            prefix = 0
            for k in range(max_len, 0, -1):
                if text.endswith(t[:k]):
                    prefix = k
                    break
            score = prefix
            if f'"name":"{name}"' in text:
                score += 1000
            if score > best_prefix + (1000 if f'"name":"{best}"' in text and best in self.targets_by_name else 0):
                pass
            # choose best by score (name match dominates, then prefix)
            if score > (best_prefix + (1000 if False else 0)):
                # recompute best_score properly
                pass
        # simpler: score by (name_present, prefix_len)
        scored = []
        for name, t in self.targets_by_name.items():
            prefix = 0
            max_len = min(len(text), len(t))
            for k in range(max_len, 0, -1):
                if text.endswith(t[:k]):
                    prefix = k
                    break
            name_present = 1 if f'"name":"{name}"' in text else 0
            scored.append((name_present, prefix, t))
        scored.sort()
        best = scored[-1][2]
        best_prefix = scored[-1][1]

        next_char = "}"
        if best_prefix < len(best):
            next_char = best[best_prefix]

        logits = [-10.0] * len(self.tokenizer.vocab)
        tid = self.tokenizer.tok_to_id.get(next_char)
        if tid is not None:
            logits[tid] = 10.0
        for ch in " 0123456789.-":
            tid2 = self.tokenizer.tok_to_id.get(ch)
            if tid2 is not None and logits[tid2] < 0:
                logits[tid2] = -5.0
        return logits

    def get_path_to_tokenizer_file(self) -> str:
        return ""

    def get_path_to_vocab_file(self) -> str:
        return ""

    def get_path_to_merges_file(self) -> str:
        return ""


def _run_engine(tmp_path: Path, functions, prompts, targets) -> list[dict]:
    tokenizer = FakeTokenizer()
    slm = ScriptedSLM(tokenizer, targets)
    out = tmp_path / "out.json"
    engine = ConstrainedEngine(
        slm=slm,  # type: ignore[arg-type]
        functions=functions,
        prompts=prompts,
        output_path=out,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        model_name="fake",
    )
    results = engine.run()
    assert out.exists()
    saved = json.loads(out.read_text())
    assert saved == results
    return results


def test_multiple_prompts_mixed(tmp_path: Path) -> None:
    functions = [
        FunctionDef(name="fn_add_numbers", description="add", parameters={"a": {"type": "number"}, "b": {"type": "number"}}, returns={"type": "number"}),
        FunctionDef(name="fn_greet", description="greet", parameters={"name": {"type": "string"}}, returns={"type": "string"}),
    ]
    cases = [
        (PromptDef(prompt="What is the sum of 20 and 22?"), {"fn_add_numbers": '{"name":"fn_add_numbers","parameters":{"a":20,"b":22}}'}, "fn_add_numbers"),
        (PromptDef(prompt="Greet Alice"), {"fn_greet": '{"name":"fn_greet","parameters":{"name":"Alice"}}'}, "fn_greet"),
        (PromptDef(prompt="What is the sum of -5 and 3?"), {"fn_add_numbers": '{"name":"fn_add_numbers","parameters":{"a":-5,"b":3}}'}, "fn_add_numbers"),
    ]
    got = []
    for i, (prompt, targets, expected_name) in enumerate(cases):
        case_dir = tmp_path / str(i)
        case_dir.mkdir()
        results = _run_engine(case_dir, functions, [prompt], targets)
        got.append(results[0])
        assert results[0]["name"] == expected_name
    assert len(got) == 3
    assert isinstance(got[0]["parameters"]["a"], (int, float))
    assert isinstance(got[1]["parameters"]["name"], str)


def test_string_param(tmp_path: Path) -> None:
    functions = [FunctionDef(name="fn_greet", description="greet", parameters={"name": {"type": "string"}}, returns={"type": "string"})]
    prompts = [PromptDef(prompt="Say hello to Bob")]
    targets = {"fn_greet": '{"name":"fn_greet","parameters":{"name":"Bob"}}'}
    results = _run_engine(tmp_path, functions, prompts, targets)
    assert results[0]["name"] == "fn_greet"
    assert results[0]["parameters"]["name"] == "Bob"


def test_negative_and_float_numbers(tmp_path: Path) -> None:
    functions = [FunctionDef(name="fn_add_numbers", description="add", parameters={"a": {"type": "number"}, "b": {"type": "number"}}, returns={"type": "number"})]
    prompts = [PromptDef(prompt="Add -1.5 and 2.5")]
    targets = {"fn_add_numbers": '{"name":"fn_add_numbers","parameters":{"a":-1.5,"b":2.5}}'}
    results = _run_engine(tmp_path, functions, prompts, targets)
    assert results[0]["parameters"]["a"] == -1.5
    assert results[0]["parameters"]["b"] == 2.5
