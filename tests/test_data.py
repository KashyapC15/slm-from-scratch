from collections import Counter

import pytest

from slm.data import DataConfig, build, clean, iter_texts, process, reject_reason

CFG = DataConfig(min_chars=10, shard_chars=60)


def story(i: int) -> str:
    return f"Once upon a time there was a small cat number {i}."


@pytest.mark.parametrize("good", ["it\u2019s", "\u201chi\u201d", "wait\u2026", "caf\u00e9"])
def test_clean_repairs_text_decoded_as_cp1252(good):
    # latin-1 fallback stands in for the bytes cp1252 leaves undefined
    damaged = "".join(
        bytes([b]).decode("cp1252") if b not in (0x81, 0x8D, 0x8F, 0x90, 0x9D) else chr(b)
        for b in good.encode("utf-8")
    )
    assert damaged != good
    assert clean(damaged) == clean(good)


def test_clean_handles_truncated_closing_quote():
    assert clean("\u00e2\u20ac\u0153Hi!\u00e2\u20ac she said") == '"Hi!" she said'


def test_clean_handles_truncated_quote_next_to_other_damage():
    assert clean("Well\u00e2\u20ac\u00a6\u00e2\u20ac he said") == 'Well..." he said'
    assert clean("the dogs\u00e2\u20ac\u2122\u00e2\u20ac") == "the dogs'\""


def test_clean_keeps_valid_accents_and_paragraphs():
    assert clean("A caf\u00e9.  \r\n\r\n\r\n  The end. ") == "A caf\u00e9.\n\nThe end."


def test_clean_is_idempotent():
    once = clean("\u00e2\u20ac\u0153Hi\u00e2\u20ac\u009d \u00a0 it\u2019s\n\n\n me\x00")
    assert clean(once) == once


def test_reject_reasons():
    assert reject_reason("short", CFG) == "too_short"
    assert reject_reason(story(1) + "<|endoftext|>", CFG) == "special_token"
    assert reject_reason("\u4f60" * 20, CFG) == "non_ascii"
    assert reject_reason(story(1), CFG) is None


def test_process_counts_add_up():
    stats = Counter()
    out = list(process([story(1), story(1).upper(), "", story(2)], CFG, set(), stats))
    assert out == [story(1), story(2)]
    assert stats["removed_duplicate"] == 1 and stats["removed_too_short"] == 1
    removed = sum(v for k, v in stats.items() if k.startswith("removed_"))
    assert stats["docs_in"] == stats["docs_out"] + removed


def test_build_round_trip_without_leakage(tmp_path):
    out, scratch = tmp_path / "drive", tmp_path / "work"
    sources = {"val": [story(0), story(1)], "train": [story(i) for i in range(1, 8)]}
    stats = build(out, scratch, CFG, sources)
    val, train = list(iter_texts(out, "val")), list(iter_texts(out, "train"))
    assert val == [story(0), story(1)]
    assert train == [story(i) for i in range(2, 8)]
    assert len(stats["splits"]["train"]["shards"]) > 1
    assert not list(scratch.iterdir())

    # a second call reuses the result; a changed config must not be silently ignored
    assert build(out, scratch, CFG, {}) == stats
    with pytest.raises(ValueError):
        build(out, scratch, DataConfig(), {})


def test_interrupted_build_is_not_reported_complete(tmp_path):
    def dies():
        yield story(5)
        raise RuntimeError("session ended")

    with pytest.raises(RuntimeError):
        build(tmp_path / "d", tmp_path / "w", CFG, {"val": [story(0)], "train": dies()})
    assert not (tmp_path / "d" / "stats.json").exists()
    stats = build(tmp_path / "d", tmp_path / "w", CFG, {"val": [story(0)], "train": [story(5)]})
    assert stats["splits"]["train"]["docs_out"] == 1
