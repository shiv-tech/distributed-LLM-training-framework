"""Reversible byte tokens, educational byte-pair merges and optional local tokenizers."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol


class Tokenizer(Protocol):
    eos_id: int
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


class BytePair:
    """0 is padding, 1 is EOS, 2..257 are bytes. Empty merges give the byte tokenizer."""

    eos_id = 1

    def __init__(self, merges: Iterable[tuple[int, int]] = ()):
        self.merges = list(merges)
        self.vocab_size = 258 + len(self.merges)
        self.vocab = {i + 2: bytes([i]) for i in range(256)}
        for token, (left, right) in enumerate(self.merges, start=258):
            if left not in self.vocab or right not in self.vocab:
                raise ValueError("merge refers to an unknown byte-pair token")
            self.vocab[token] = self.vocab[left] + self.vocab[right]

    @staticmethod
    def _merge(ids: list[int], pair: tuple[int, int], token: int) -> list[int]:
        result = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                result.append(token)
                i += 2
            else:
                result.append(ids[i])
                i += 1
        return result

    @classmethod
    def train(cls, corpus: Iterable[str], size: int = 512, min_frequency: int = 2) -> BytePair:
        if size < 258 or min_frequency <= 0:
            raise ValueError("vocab size must be >=258 and frequency positive")
        docs = [[b + 2 for b in text.encode()] for text in corpus]
        merges = []
        for token in range(258, size):
            counts = Counter(pair for ids in docs for pair in itertools.pairwise(ids))
            if not counts:
                break
            pair = min(counts, key=lambda p: (-counts[p], p))
            if counts[pair] < min_frequency:
                break
            merges.append(pair)
            docs = [cls._merge(ids, pair, token) for ids in docs]
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        ids = [b + 2 for b in text.encode()]
        for token, pair in enumerate(self.merges, start=258):
            ids = self._merge(ids, pair, token)
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab.get(i, b"\xef\xbf\xbd") for i in ids if i not in (0, 1)).decode(
            errors="replace"
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"format": "titan-bpe-1", "merges": self.merges}), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> BytePair:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("format") != "titan-bpe-1":
            raise ValueError("unrecognized BPE format")
        return cls((int(a), int(b)) for a, b in doc["merges"])


class SentencePiece:
    def __init__(self, path: str):
        import sentencepiece as sp

        self.model = sp.SentencePieceProcessor(model_file=path)
        self.vocab_size = self.model.vocab_size()
        self.eos_id = self.model.eos_id()
        if self.eos_id < 0:
            raise ValueError("model needs an EOS token")

    def encode(self, text: str) -> list[int]:
        return self.model.encode(text, out_type=int)

    def decode(self, ids: list[int]) -> str:
        return self.model.decode(ids)


class HFTokenizer:
    def __init__(self, path: str):
        from tokenizers import Tokenizer as HF

        builder = HF.from_file(path)
        self.model: Any = builder.compile() if hasattr(builder, "compile") else builder
        self.vocab_size = self.model.get_vocab_size()
        eos = next(
            (
                i
                for name in ("</s>", "<|endoftext|>", "<|end_of_text|>", "[SEP]", "<eos>")
                if (i := self.model.token_to_id(name)) is not None
            ),
            None,
        )
        if eos is None:
            raise ValueError("tokenizer.json must define a recognized EOS or SEP token")
        self.eos_id = eos

    def encode(self, text: str) -> list[int]:
        return self.model.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.model.decode(ids)


def load_tokenizer(spec: str) -> Tokenizer:
    if spec == "byte":
        return BytePair()
    kind, sep, path = spec.partition(":")
    if sep and path:
        if kind == "bpe":
            return BytePair.load(path)
        if kind == "sp":
            return SentencePiece(path)
        if kind == "hf":
            return HFTokenizer(path)
    raise ValueError("expected byte, bpe:path, sp:path or hf:path")
