"""Phase 2 - dataset engineering.

raw stories -> clean -> filter -> deduplicate -> gzipped JSONL shards + stats.json

`build()` writes shards to fast local disk and copies each finished split to
Drive. stats.json is written last, so its presence means the dataset is complete.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

DATASET = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"  # pinned: same data every run
STATS_FILE = "stats.json"


@dataclass(frozen=True)
class DataConfig:
    dataset: str = DATASET
    revision: str = REVISION
    min_chars: int = 100              # shorter stories are fragments
    max_non_ascii: float = 0.02       # above this the text is corrupt or not English
    shard_chars: int = 100_000_000    # characters per shard, before compression


# --- cleaning ---------------------------------------------------------------

def _cp1252_bytes() -> dict[str, int]:
    """Character -> byte, for text that was UTF-8 but got decoded as cp1252."""
    table = {}
    for b in range(0x80, 0x100):
        table[chr(b)] = b  # bytes cp1252 leaves undefined usually survive as-is
        try:
            table[bytes([b]).decode("cp1252")] = b
        except UnicodeDecodeError:
            pass
    return table


_TO_BYTE = _cp1252_bytes()
_NON_ASCII_RUN = re.compile(r"[^\x00-\x7f]+")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")  # all but tab and newline
_PUNCT = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2026": "...", "\u00a0": " ", "\u200b": None, "\ufeff": None,
})


def _decode(damaged: str) -> str | None:
    try:
        return bytes(_TO_BYTE[ch] for ch in damaged).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def _repair_quote(match: re.Match[str]) -> str:
    # A closing quote often lost its last byte (0x9d), leaving only two characters.
    return _decode(match.group()) or '"' + match.group(1)


def _repair_run(match: re.Match[str]) -> str:
    run = match.group()
    return _decode(run) or re.sub("\u00e2\u20ac(.?)", _repair_quote, run)


def clean(text: str) -> str:
    """Repair encoding damage, use plain quotes, tidy whitespace."""
    if not text.isascii():  # most stories are pure ASCII, so skip the slow steps
        text = _NON_ASCII_RUN.sub(_repair_run, text)
        text = unicodedata.normalize("NFC", text).translate(_PUNCT)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def reject_reason(text: str, cfg: DataConfig) -> str | None:
    """Why a cleaned story should be dropped, or None to keep it."""
    if len(text) < cfg.min_chars:
        return "too_short"
    if "<|" in text:
        return "special_token"  # would collide with the tokenizer's <|endoftext|>
    if not text.isascii() and sum(ord(c) > 127 for c in text) > cfg.max_non_ascii * len(text):
        return "non_ascii"
    return None


def fingerprint(text: str) -> bytes:
    """Hash that ignores case and whitespace, so trivial variants count as duplicates."""
    key = " ".join(text.lower().split())
    return hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()


def process(texts: Iterable[str], cfg: DataConfig, seen: set[bytes], stats: Counter) -> Iterator[str]:
    """Yield clean, unique stories. Updates `seen` and `stats` in place."""
    for raw in texts:
        stats["docs_in"] += 1
        stats["chars_in"] += len(raw)
        text = clean(raw)
        reason = reject_reason(text, cfg)
        if reason is None:
            fp = fingerprint(text)
            if fp in seen:
                reason = "duplicate"
            else:
                seen.add(fp)
        if reason is not None:
            stats[f"removed_{reason}"] += 1
            continue
        stats["docs_out"] += 1
        stats["chars_out"] += len(text)
        yield text


# --- shards -----------------------------------------------------------------

def write_shards(texts: Iterable[str], out_dir: Path, split: str, shard_chars: int) -> list[str]:
    """Write one {"text": ...} JSON object per line. Returns the file names."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    f, size = None, 0
    try:
        for text in texts:
            if f is None or size >= shard_chars:
                if f is not None:
                    f.close()
                names.append(f"{split}-{len(names):05d}.jsonl.gz")
                f = gzip.open(out_dir / names[-1], "wt", encoding="utf-8", compresslevel=3)
                size = 0
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            size += len(text)
    finally:
        if f is not None:
            f.close()
    return names


def iter_texts(data_dir: Path, split: str) -> Iterator[str]:
    """Read one split back. Phase 3 trains the tokenizer from this."""
    for name in load_stats(data_dir)["splits"][split]["shards"]:
        with gzip.open(Path(data_dir) / name, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["text"]


def load_stats(data_dir: Path) -> dict:
    return json.loads((Path(data_dir) / STATS_FILE).read_text(encoding="utf-8"))


# --- pipeline ---------------------------------------------------------------

def hub_splits(cfg: DataConfig) -> dict[str, Iterable[str]]:
    from datasets import load_dataset

    def texts(split: str) -> Iterator[str]:
        for row in load_dataset(cfg.dataset, split=split, revision=cfg.revision):
            yield row["text"]

    return {"val": texts("validation"), "train": texts("train")}


def build(
    out_dir: Path,
    scratch_dir: Path,
    cfg: DataConfig = DataConfig(),
    sources: dict[str, Iterable[str]] | None = None,
    force: bool = False,
) -> dict:
    """Build the dataset, or return the existing stats if it is already built."""
    out_dir, scratch_dir = Path(out_dir), Path(scratch_dir)
    if (out_dir / STATS_FILE).exists() and not force:
        stats = load_stats(out_dir)
        if stats["config"] != asdict(cfg):
            raise ValueError(f"{out_dir} was built with a different config; pass force=True to rebuild")
        return stats

    sources = sources if sources is not None else hub_splits(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / STATS_FILE).unlink(missing_ok=True)

    # val goes first and shares `seen` with train, so any training story that
    # also appears in val is dropped from train. Otherwise val loss would flatter us.
    seen: set[bytes] = set()
    splits = {}
    for split in ("val", "train"):
        for old in out_dir.glob(f"{split}-*.jsonl.gz"):
            old.unlink()
        counts: Counter = Counter()
        names = write_shards(process(sources[split], cfg, seen, counts), scratch_dir, split, cfg.shard_chars)
        for name in names:
            shutil.copyfile(scratch_dir / name, out_dir / name)
            (scratch_dir / name).unlink()
        splits[split] = {**counts, "shards": names}

    stats = {"config": asdict(cfg), "splits": splits}
    (out_dir / STATS_FILE).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def report(stats: dict) -> None:
    for split, s in stats["splits"].items():
        print(f"[{split}]")
        print(f"  documents  : {s.get('docs_in', 0):>13,} -> {s.get('docs_out', 0):,}")
        print(f"  characters : {s.get('chars_in', 0):>13,} -> {s.get('chars_out', 0):,}")
        for key in sorted(k for k in s if k.startswith("removed_")):
            print(f"  removed    : {s[key]:>13,} {key.removeprefix('removed_')}")
        print(f"  shards     : {len(s['shards']):>13,}")
