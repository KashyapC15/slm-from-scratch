import random
from collections import Counter

import pytest

from slm.tokenizer import EOT, SPECIAL_TOKENS, Tokenizer, evaluate, learn_merges, merge_pair

CORPUS = [
    "Once upon a time, there was a little cat. The cat's name was Tim.",
    "Tim didn't like the rain, but the little cat liked the sun!",
    "\"Hello,\" said the cat. \"It's 10 o'clock.\"\n\nThe end.",
] * 5


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train(CORPUS, vocab_size=330)


def naive_merges(counts, n):
    """Textbook BPE: recount everything at each step."""
    words = {w: list(w.encode("utf-8")) for w in counts}
    merges = []
    while len(merges) < n:
        pairs = Counter()
        for w, ids in words.items():
            for p in zip(ids, ids[1:]):
                pairs[p] += counts[w]
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        if pairs[best] < 2:
            break
        words = {w: merge_pair(ids, best, 256 + len(merges)) for w, ids in words.items()}
        merges.append(best)
    return merges


def test_merge_pair_handles_overlaps():
    assert merge_pair([1, 1, 1, 2], (1, 1), 9) == [9, 1, 2]


def test_fast_training_matches_naive_bpe():
    rng = random.Random(0)
    for _ in range(50):
        counts = {"".join(rng.choices("aab", k=rng.randint(1, 10))): rng.randint(1, 9) for _ in range(20)}
        assert learn_merges(counts, 40) == naive_merges(counts, 40)


@pytest.mark.parametrize("text", [
    "", " ", "a", "Once upon a time", "  double  spaces \n\n\n and tabs\t\t", "snake_case __init__ 123456",
    "caf\u00e9 \u4f60\u597d \U0001f393 \u0645\u0631\u062d\u0628\u0627", "\x00\x01\u2028\u00a0", "x\u00b2 \u00bd", "'s 'S don't 'tis", EOT,
])
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text
    assert tok.decode(tok.encode(text, allow_special=True)) == text


def test_round_trip_random_unicode(tok):
    rng = random.Random(1)
    for _ in range(300):
        points = (rng.choice([rng.randrange(0x80), rng.randrange(0xD800), rng.randrange(0xE000, 0x110000)]) for _ in range(30))
        text = "".join(map(chr, points))
        assert tok.decode(tok.encode(text)) == text


def test_special_tokens_need_opt_in(tok):
    assert tok.eot_id not in tok.encode(f"a{EOT}b")
    assert tok.encode(f"a{EOT}b", allow_special=True) == tok.encode("a") + [tok.eot_id] + tok.encode("b")


def test_paragraph_break_is_one_token():
    tok = Tokenizer.train(["One.\n\nTwo."] * 5, vocab_size=300)
    assert len(tok.encode("\n\n")) == 1


def test_ids_fit_vocab(tok):
    assert tok.vocab_size == 256 + len(tok.merges) + len(SPECIAL_TOKENS) <= 330
    assert sorted(tok.special.values()) == list(range(tok.vocab_size - len(SPECIAL_TOKENS), tok.vocab_size))


def test_save_load(tok, tmp_path):
    tok.save(tmp_path / "t.json")
    again = Tokenizer.load(tmp_path / "t.json")
    assert again.vocab_size == tok.vocab_size and again.special == tok.special
    assert again.encode(CORPUS[0]) == tok.encode(CORPUS[0])


def test_decode_survives_a_cut_character(tok):
    assert tok.decode("\u00e9".encode("utf-8")[:1]) == "\ufffd"


def test_evaluate(tok):
    r = evaluate(tok, CORPUS)
    assert r["round_trip_failures"] == 0 and r["docs"] == len(CORPUS) and r["bytes_per_token"] > 1.5
