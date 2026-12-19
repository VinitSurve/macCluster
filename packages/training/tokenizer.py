"""Pure-Python byte-level BPE tokenizer loaded directly from extracted Qwen3 GGUF metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs], strict=True))


# Qwen2/Qwen3 pre-tokenization pattern (attaches leading space to words, digits individually or grouped)
_SPLIT_RE = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<think>|</think>|'s|'t|'re|'ve|'m|'ll|'d|"
    r" ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+)"
)


class Qwen3GGUFTokenizer:
    def __init__(self, json_path: Path) -> None:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.tokens: list[str] = data["tokens"]
        self.token_to_id: dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self.eos_token_id: int = int(data["eos_token_id"])
        self.pad_token_id: int = int(data["pad_token_id"])
        self.bos_token_id: int = int(data["bos_token_id"])
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(data["merges"]):
            parts = merge.split(" ", 1)
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank
        self._special = {
            t for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>") if t in self.token_to_id
        }
        self._cache: dict[str, list[str]] = {}

    def _bpe(self, token: str) -> list[str]:
        if token in self._cache:
            return self._cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return list(word)
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**12))
            if best not in self.bpe_ranks:
                break
            first, second = best
            new_word: list[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        res = list(word)
        if len(self._cache) < 50_000:
            self._cache[token] = res
        return res

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in _SPLIT_RE.findall(text):
            if piece in self._special:
                ids.append(self.token_to_id[piece])
                continue
            encoded = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(encoded):
                tid = self.token_to_id.get(tok)
                if tid is not None:
                    ids.append(tid)
        return ids

    def decode(self, ids: list[int]) -> str:
        raw_bytes = bytearray()
        special_chunks: list[str] = []
        out: list[str] = []
        for tid in ids:
            if tid < 0 or tid >= len(self.tokens):
                continue
            tok = self.tokens[tid]
            if tok in self._special:
                if raw_bytes:
                    out.append(raw_bytes.decode("utf-8", errors="replace"))
                    raw_bytes.clear()
                out.append(tok)
            else:
                for ch in tok:
                    raw_bytes.append(self.byte_decoder.get(ch, ord("?")))
        if raw_bytes:
            out.append(raw_bytes.decode("utf-8", errors="replace"))
        _ = special_chunks
        return "".join(out)
