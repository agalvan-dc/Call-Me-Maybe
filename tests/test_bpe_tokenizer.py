import json
from pathlib import Path

from src.bpe_tokenizer import BPETokenizer, _bytes_to_unicode


def _make_minimal_vocab_merges(tmp_path: Path) -> tuple[str, str]:
    # Build a minimal GPT-2-style byte-level vocab: all base byte symbols + a few merges.
    byte_encoder = _bytes_to_unicode()
    vocab: dict[str, int] = {}
    # base chars
    for b, ch in byte_encoder.items():
        vocab[ch] = len(vocab)
    # add some merged tokens
    # "he", "ll", "lo", "hello", "Ġw", "Ġwo", "Ġwor", "Ġworld" (Ġ is space marker)
    space = byte_encoder[ord(" ")]
    merges = [
        ("h", "e"),
        ("l", "l"),
        ("ll", "o"),
        ("he", "llo"),
        (space, "w"),
        (space + "w", "o"),
        (space + "wo", "r"),
        (space + "wor", "l"),
        (space + "worl", "d"),
    ]
    for a, b in merges:
        merged = a + b
        if merged not in vocab:
            vocab[merged] = len(vocab)
    vocab_path = tmp_path / "vocab.json"
    merges_path = tmp_path / "merges.txt"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    merges_path.write_text(
        "#version: 0.2\n" + "\n".join(f"{a} {b}" for a, b in merges) + "\n",
        encoding="utf-8",
    )
    return str(vocab_path), str(merges_path)


def test_bpe_roundtrip_basic(tmp_path: Path) -> None:
    vocab_path, merges_path = _make_minimal_vocab_merges(tmp_path)
    tok = BPETokenizer(vocab_path=vocab_path, merges_path=merges_path)

    text = "hello world"
    ids = tok.encode(text)
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)
    decoded = tok.decode(ids)
    assert decoded == text


def test_bpe_roundtrip_punctuation_and_numbers(tmp_path: Path) -> None:
    vocab_path, merges_path = _make_minimal_vocab_merges(tmp_path)
    tok = BPETokenizer(vocab_path=vocab_path, merges_path=merges_path)

    text = "What is the sum of 20 and 22?"
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_bpe_empty(tmp_path: Path) -> None:
    vocab_path, merges_path = _make_minimal_vocab_merges(tmp_path)
    tok = BPETokenizer(vocab_path=vocab_path, merges_path=merges_path)
    assert tok.encode("") == []
    assert tok.decode([]) == ""


def test_bpe_unicode_roundtrip(tmp_path: Path) -> None:
    vocab_path, merges_path = _make_minimal_vocab_merges(tmp_path)
    tok = BPETokenizer(vocab_path=vocab_path, merges_path=merges_path)
    text = "Hola ñandú café 42"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
