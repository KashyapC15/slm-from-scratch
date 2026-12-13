"""Phase 3 - byte-level BPE tokenizer, written from scratch.

Text is split into word-like chunks, each chunk becomes UTF-8 bytes, and the
most frequent adjacent pairs are merged into new tokens. Every byte is in the
vocabulary, so any text can be encoded and decoded without loss.

Token ids: 0-255 raw bytes | then one id per merge | special tokens last.
"""
from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import islice
from pathlib import Path

EOT = "<|endoftext|>"
# <|pad|>, <|user|> and <|assistant|> are reserved now for Phase 6, because adding
# them later would change the vocabulary size of an already trained model.
SPECIAL_TOKENS = (EOT, "<|pad|>", "<|user|>", "<|assistant|>")

# Contractions | words | digits | punctuation | newlines | other whitespace. A word carries its
# leading space, so " cat" is one token. The alternatives cover every character.
SPLIT_PATTERN = (
    r"'(?:s|t|re|ve|m|ll|d)\b"
    r"| ?[^\W\d_]+"
    r"| ?\d{1,3}"
    r"| ?(?:[^\s\w]|_)+"
    r"|\n+|\s+(?!\S)|\s+"
)

Pair = tuple[int, int]


def merge_pair(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace each occurrence of `pair` in `ids`, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def learn_merges(chunk_counts: dict[str, int], num_merges: int) -> list[Pair]:
    """The BPE training loop. Ties are broken by lowest pair, so it is deterministic.

    Only the chunks containing the merged pair are touched at each step. The heap
    may hold outdated counts; those entries are skipped when they surface.
    """
    words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
    freqs = list(chunk_counts.values())

    pair_counts: Counter[Pair] = Counter()
    pair_words: defaultdict[Pair, set[int]] = defaultdict(set)
    for w, ids in enumerate(words):
        for pair in zip(ids, ids[1:]):
            pair_counts[pair] += freqs[w]
            pair_words[pair].add(w)
    heap = [(-n, pair) for pair, n in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[Pair] = []
    while len(merges) < num_merges and heap:
        neg, pair = heapq.heappop(heap)
        if pair_counts.get(pair, 0) != -neg:
            continue  # outdated
        if -neg < 2:
            break  # nothing left that repeats
        new_id = 256 + len(merges)
        merges.append(pair)

        changed: set[Pair] = set()
        for w in pair_words.pop(pair):
            old, new = words[w], merge_pair(words[w], pair, new_id)
            for p in zip(old, old[1:]):
                pair_counts[p] -= freqs[w]
                changed.add(p)
            for p in zip(new, new[1:]):
                pair_counts[p] += freqs[w]
                pair_words[p].add(w)
                changed.add(p)
            words[w] = new
        for p in changed:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
            else:
                del pair_counts[p]
    return merges


class Tokenizer:
    def __init__(
        self,
        merges: Iterable[Pair],
        special_tokens: Iterable[str] = SPECIAL_TOKENS,
        pattern: str = SPLIT_PATTERN,
    ):
        self.merges = [tuple(p) for p in merges]
        self.pattern = pattern
        self._split = re.compile(pattern).findall
        self._rank = {pair: 256 + i for i, pair in enumerate(self.merges)}

        self.token_bytes = [bytes([b]) for b in range(256)]
        for a, b in self.merges:
            self.token_bytes.append(self.token_bytes[a] + self.token_bytes[b])
        self.special = {}
        for name in special_tokens:
            self.special[name] = len(self.token_bytes)
            self.token_bytes.append(name.encode("utf-8"))
        self._special_split = re.compile("(" + "|".join(map(re.escape, self.special)) + ")")
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes)

    @property
    def eot_id(self) -> int:
        return self.special[EOT]

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, max_docs: int | None = None) -> Tokenizer:
        num_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(SPECIAL_TOKENS)}")
        split = re.compile(SPLIT_PATTERN).findall
        counts: Counter[str] = Counter()
        for text in islice(texts, max_docs):
            counts.update(split(text))
        return cls(learn_merges(counts, num_merges))

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            # apply the earliest-learned merge first, as in training
            pair = min(zip(ids, ids[1:]), key=lambda p: self._rank.get(p, float("inf")))
            if pair not in self._rank:
                break
            ids = merge_pair(ids, pair, self._rank[pair])
        return ids

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._cache
        for chunk in self._split(text):
            ids = cache.get(chunk)
            if ids is None:
                ids = self._encode_chunk(chunk)
                if len(cache) < 500_000:  # words repeat constantly; cap the memory used
                    cache[chunk] = ids
            out.extend(ids)
        return out

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Text -> ids.

        By default "<|endoftext|>" inside `text` is ordinary characters, so user
        input cannot inject control tokens. Set allow_special=True for trusted
        templates.
        """
        if not allow_special:
            return self._encode_plain(text)
        out: list[int] = []
        for part in self._special_split.split(text):
            if part in self.special:
                out.append(self.special[part])
            else:
                out.extend(self._encode_plain(part))
        return out

    def decode(self, ids: Iterable[int]) -> str:
        # A model may stop in the middle of a character, hence errors="replace".
        return b"".join(self.token_bytes[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "pattern": self.pattern,
            "special_tokens": list(self.special),
            "merges": self.merges,
        }
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Tokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["merges"], data["special_tokens"], data["pattern"])


def evaluate(tok: Tokenizer, texts: Iterable[str]) -> dict:
    """Round-trip every text and measure compression."""
    docs = chars = n_bytes = tokens = failures = 0
    used: set[int] = set()
    for text in texts:
        ids = tok.encode(text)
        failures += tok.decode(ids) != text
        docs += 1
        chars += len(text)
        n_bytes += len(text.encode("utf-8"))
        tokens += len(ids)
        used.update(ids)
    return {
        "vocab_size": tok.vocab_size,
        "docs": docs,
        "round_trip_failures": failures,
        "tokens": tokens,
        "bytes_per_token": n_bytes / max(tokens, 1),
        "chars_per_token": chars / max(tokens, 1),
        "tokens_per_doc": tokens / max(docs, 1),
        "vocab_used": len(used) / tok.vocab_size,
    }
