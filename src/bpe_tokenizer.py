"""Byte-level BPE tokenizer loaded from HuggingFace tokenizer files.

This module implements public ``encode`` and ``decode`` methods so the engine
does not depend on ``Small_LLM_Model.encode`` / ``decode``. It uses the model
files exposed by the SDK (``get_path_to_tokenizer_file`` / vocab / merges).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# GPT-2 byte-to-unicode mapping used by byte-level BPE tokenizers.


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class BPETokenizer:
    """Minimal byte-level BPE tokenizer (Qwen/GPT-2 style)."""

    def __init__(
        self,
        tokenizer_json_path: str | None = None,
        vocab_path: str | None = None,
        merges_path: str | None = None,
    ) -> None:
        self.encoder: dict[str, int] = {}
        self.decoder: dict[int, str] = {}
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        self.special_tokens: dict[str, int] = {}
        self._cache: dict[str, list[str]] = {}
        self._byte_encoder = _bytes_to_unicode()
        self._byte_decoder = {v: k for k, v in self._byte_encoder.items()}
        # Default GPT-2 pretokenizer pattern; overridden when tokenizer.json
        # provides one.
        # GPT-2-style pre-tokenization pattern (stdlib re compatible).
        self._pat = re.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-zÀ-ÖØ-öø-ÿĀ-ſƀ-ɏ]+| ?[0-9]+"
            r"| ?[^\sA-Za-z0-9À-ÖØ-öø-ÿĀ-ſƀ-ɏ]+|\s+(?!\S)|\s+",
            re.IGNORECASE,
        )

        if tokenizer_json_path and Path(tokenizer_json_path).exists():
            self._load_tokenizer_json(tokenizer_json_path)
        elif vocab_path and merges_path:
            self._load_vocab_merges(vocab_path, merges_path)
        else:
            raise ValueError(
                "A tokenizer.json path or vocab+merges paths are required."
            )

    def _load_tokenizer_json(self, path: str) -> None:
        data: dict[str, Any] = json.loads(
            Path(path).read_text(encoding="utf-8")
        )
        model = data.get("model", {})
        vocab = model.get("vocab", {})
        merges = model.get("merges", [])
        self.encoder = {str(k): int(v) for k, v in vocab.items()}
        self.decoder = {v: k for k, v in self.encoder.items()}

        # Merges may be ["a b", ...] or [["a","b"], ...]
        ranked: list[tuple[str, str]] = []
        for merge in merges:
            if isinstance(merge, str):
                parts = merge.split()
                if len(parts) == 2:
                    ranked.append((parts[0], parts[1]))
            elif isinstance(merge, list) and len(merge) == 2:
                ranked.append((str(merge[0]), str(merge[1])))
        self.bpe_ranks = {pair: i for i, pair in enumerate(ranked)}

        for token in data.get("added_tokens", []):
            if isinstance(token, dict):
                content = str(token.get("content", ""))
                tid = int(token.get("id", -1))
                if content and tid >= 0:
                    self.special_tokens[content] = tid
                    self.encoder[content] = tid
                    self.decoder[tid] = content

        pre = data.get("pre_tokenizer")
        pattern = self._extract_pattern(pre)
        if pattern:
            try:
                self._pat = re.compile(pattern)
            except re.error:
                pass

    def _extract_pattern(self, pre: Any) -> str | None:
        """Extract a regex pattern from a HF pre_tokenizer config."""
        if not isinstance(pre, dict):
            return None
        ptype = pre.get("type")
        if ptype == "ByteLevel":
            # ByteLevel uses GPT-2 style splitting internally; keep default.
            return None
        if ptype == "Split":
            pat = pre.get("pattern")
            if isinstance(pat, dict):
                return pat.get("Regex") or pat.get("String")
            if isinstance(pat, str):
                return pat
        if ptype == "Sequence":
            for part in pre.get("pretokenizers", []):
                found = self._extract_pattern(part)
                if found:
                    return found
        return None

    def _load_vocab_merges(self, vocab_path: str, merges_path: str) -> None:
        vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.encoder = {str(k): int(v) for k, v in vocab.items()}
        self.decoder = {v: k for k, v in self.encoder.items()}
        merges_lines = Path(merges_path).read_text(
            encoding="utf-8"
        ).splitlines()
        ranked: list[tuple[str, str]] = []
        for line in merges_lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 2:
                ranked.append((parts[0], parts[1]))
        self.bpe_ranks = {pair: i for i, pair in enumerate(ranked)}

    def _bpe(self, token: str) -> list[str]:
        cached = self._cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if not word:
            return []
        while len(word) > 1:
            pairs = {
                (word[i], word[i + 1]): self.bpe_ranks.get(
                    (word[i], word[i + 1]), float("inf")
                )
                for i in range(len(word) - 1)
            }
            best = min(pairs, key=lambda p: pairs[p])
            if best not in self.bpe_ranks:
                break
            first, second = best
            merged: list[str] = []
            i = 0
            while i < len(word):
                if (
                    i < len(word) - 1
                    and word[i] == first
                    and word[i + 1] == second
                ):
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        self._cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs using byte-level BPE."""
        if not text:
            return []
        ids: list[int] = []
        # Handle special tokens as atomic units when present.
        remaining = text
        while remaining:
            # Find earliest special token occurrence.
            next_pos: int | None = None
            next_tok: str | None = None
            for tok in self.special_tokens:
                pos = remaining.find(tok)
                if pos != -1 and (next_pos is None or pos < next_pos):
                    next_pos, next_tok = pos, tok
            if next_pos is None or next_tok is None:
                ids.extend(self._encode_plain(remaining))
                break
            if next_pos > 0:
                ids.extend(self._encode_plain(remaining[:next_pos]))
            ids.append(self.special_tokens[next_tok])
            remaining = remaining[next_pos + len(next_tok):]
        return ids

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in self._pat.finditer(text):
            raw = match.group().encode("utf-8")
            token = "".join(self._byte_encoder[b] for b in raw)
            for bpe_token in self._bpe(token):
                token_id = self.encoder.get(bpe_token)
                if token_id is not None:
                    ids.append(token_id)
                else:
                    # Fallback: encode unknown bytes individually.
                    for ch in bpe_token:
                        tid = self.encoder.get(ch)
                        if tid is not None:
                            ids.append(tid)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a string."""
        tokens = [self.decoder.get(i, "") for i in ids]
        text = "".join(tokens)
        # Byte-level decode: map unicode chars back to bytes.
        byte_vals: list[int] = []
        for ch in text:
            bval = self._byte_decoder.get(ch)
            if bval is not None:
                byte_vals.append(bval)
            else:
                # For special/added tokens that are not byte-encoded.
                byte_vals.extend(ch.encode("utf-8"))
        return bytes(byte_vals).decode("utf-8", errors="replace")
