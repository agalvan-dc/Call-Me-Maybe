from src.cli import parse_args


def test_parse_defaults() -> None:
    cfg = parse_args([])
    assert str(cfg.functions_definition).endswith("functions_definition.json")
    assert str(cfg.input).endswith("function_calling_tests.json")
    assert str(cfg.output).endswith("function_calls.json")
    assert cfg.model == "Qwen/Qwen3-0.6B"
    assert cfg.visualize is False


def test_parse_custom() -> None:
    cfg = parse_args([
        "--functions_definition", "a.json",
        "--input", "b.json",
        "--output", "c.json",
        "--model", "Qwen/Qwen3-1.7B",
        "--verbose",
    ])
    assert str(cfg.functions_definition) == "a.json"
    assert cfg.model == "Qwen/Qwen3-1.7B"
    assert cfg.visualize is True
    assert cfg.verbose is True
