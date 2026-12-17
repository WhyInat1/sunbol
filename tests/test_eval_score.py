"""Scoring maths for the eval harness (no models, no network)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from eval import score  # noqa: E402
from eval.score import Counts, align_counts, normalize  # noqa: E402


def test_normalize_devanagari_punctuation_and_zero_width():
    assert normalize("नमस्ते, दुनिया। ") == "नमस्ते दुनिया"
    assert normalize("क‍र") == "कर"  # ZWJ removed
    assert normalize("Hello,  WORLD!!") == "hello world"


def test_normalize_nukta_precomposed_equals_decomposed():
    pre = "क़"            # क़ precomposed (composition-excluded)
    dec = "क़"      # क + nukta
    assert normalize(pre) == normalize(dec)


def test_normalize_keeps_inner_apostrophe_only():
    assert normalize("don't 'quote'") == "don't quote"


def test_normalize_urdu_letters_and_harakat():
    assert normalize("كتابَ", "ur") == "کتاب"
    assert normalize("یہ", "ur") == normalize("يه", "ur")


def test_align_counts_breakdown():
    c = align_counts("a b c d".split(), "a x c d e".split())
    assert (c.sub, c.dele, c.ins, c.ref) == (1, 0, 1, 4)
    c = align_counts("a b c".split(), [])
    assert (c.dele, c.ref) == (3, 3)
    c = align_counts([], ["x"])
    assert c.ins == 1 and math.isinf(c.rate)
    assert Counts().rate == 0.0


@pytest.mark.parametrize("ref,hyp,expect", [
    ("the cat sat", "the cat sat", 0.0),
    ("the cat sat", "the cat", 100 / 3),
    ("the cat sat", "a cat sat on", 200 / 3),
])
def test_wer_values(ref, hyp, expect):
    assert score.wer(ref, hyp) == pytest.approx(expect)


def test_cer_counts_spaces():
    c = score.cer_counts("ab cd", "ab cd")
    assert c.edits == 0 and c.ref == 5
    assert score.cer("abc", "abd") == pytest.approx(100 / 3)


def test_pooled_is_micro_average_and_indian_excludes_english():
    rows = [
        {"lang": "hi", "ref": "a b c d", "hyp": "a b c d"},      # 0/4
        {"lang": "hi", "ref": "a b", "hyp": "x b"},              # 1/2
        {"lang": "en", "ref": "one two", "hyp": ""},             # 2/2
    ]
    s = score.score_rows(rows)
    assert s["groups"]["hi"]["wer"] == pytest.approx(100 / 6, abs=0.01)
    assert s["pooled"]["wer"] == pytest.approx(300 / 8, abs=0.01)
    assert s["pooled_indian"]["wer"] == pytest.approx(100 / 6, abs=0.01)
    assert s["pooled_indian"]["n"] == 2


def test_failed_decode_counts_as_all_deleted():
    s = score.score_rows([{"lang": "hi", "ref": "a b", "hyp": "", "error": "MODEL_UNAVAILABLE"}])
    assert s["groups"]["hi"]["wer"] == 100.0 and s["groups"]["hi"]["errors"] == 1


def test_window_words_with_word_times():
    res = {"words": [{"word": "uh", "start": 0.5, "end": 0.8},      # lead window
                     {"word": "hello", "start": 3.1, "end": 3.5},
                     {"word": "edge", "start": 2.8, "end": 3.1},    # midpoint 2.95 within tolerance
                     {"word": "bye", "start": 9.0, "end": 9.4}]}    # tail window (speech ends 8.0)
    w = score.window_words(res, 3.0, 8.0, tol=0.15)
    assert (w["lead"], w["tail"], w["invented"], w["exact_times"]) == (1, 1, 2, True)


def test_window_words_segment_fallback_and_untimed():
    res = {"segments": [{"start": 0.0, "end": 2.0, "text": "a b"}]}
    w = score.window_words(res, 3.0, 8.0)
    assert w["invented"] == 2 and not w["exact_times"]
    w = score.window_words({"hyp": "x y"}, 3.0, 8.0)
    assert w["untimed"] == 2 and w["invented"] == 0


@pytest.mark.parametrize("snr,clips,limit", [(20, 60, 0), (10, 60, 0), (5, 60, 6), (5, 65, 6), (5, 9, 0),
                                             (0, 60, None)])
def test_b42_limit(snr, clips, limit):
    assert score.b42_limit(snr, clips) == limit


def test_bsl_leak_ignores_words_shared_with_main_reference():
    r = score.bsl_leak(ref="the cat sat", hyp="the cat sat news tonight", background="news tonight the weather")
    assert r["background_words"] == 3  # "the" belongs to the main reference
    assert r["leaked"] == 2
    assert r["leak_rate"] == pytest.approx(66.67, abs=0.01)


def test_insertion_excess():
    assert score.insertion_excess(Counts(0, 0, 5, 100), Counts(0, 0, 1, 100)) == 4.0
    assert score.insertion_excess(Counts(), Counts()) is None


def test_restoration_and_speed_warning_detection():
    assert not score.is_restoration({"speed": {"value": 1, "kind": None, "source": "off"}})
    assert not score.is_restoration({"speed": None})
    assert score.is_restoration({"speed": {"value": 2.0, "source": "detected"}})
    assert score.is_restoration({"speed": {"value": 1.5, "source": "off"}})
    assert score.speed_warnings({"warnings": ["no_speech", "speed_detected"]}) == ["speed_detected"]


# ---------------------------------------------------------------- RC-1 ruling F6: punctuation-only tokens
def test_punctuation_only_engine_tokens_are_not_words():
    res = {"lang": "en", "words": [{"word": "100", "start": 0.2, "end": 0.5},
                                   {"word": "%", "start": 0.5, "end": 0.6}]}
    w = score.window_words(res, 3.0, 8.0)
    assert (w["lead"], w["invented"], w["punct_tokens"]) == (1, 1, 1)
    ws, exact, punct = score.word_times(res)
    assert [t for t, _, _ in ws] == ["100"] and exact and punct == 1


@pytest.mark.parametrize("tok", ["%", "।", "-", "…", "—", "?", "॥"])
def test_is_punct_token(tok):
    assert score.is_punct_token(tok, "hi")
    assert not score.is_punct_token("a" + tok, "hi")


def test_punctuation_tokens_skipped_in_segment_fallback_and_untimed():
    w = score.window_words({"lang": "en", "segments": [{"start": 0.0, "end": 2.0, "text": "a % b"}]}, 3.0, 8.0)
    assert w["invented"] == 2 and w["punct_tokens"] == 1
    w = score.window_words({"hyp": "x ! y"}, 3.0, 8.0)
    assert w["untimed"] == 2 and w["punct_tokens"] == 1


# ---------------------------------------------------------------- RC-1 ruling F3: digit-free secondary numbers
DIGIT_ROWS = [
    {"id": "gu/001", "lang": "gu", "ref": "વર્ષ 1989 માં", "hyp": "વર્ષ ઓગણીસો નેવ્યાસી માં"},
    {"id": "hi/002", "lang": "hi", "ref": "साल १९८९ में", "hyp": "साल उन्नीस सौ नवासी में"},
    {"id": "hi/003", "lang": "hi", "ref": "आज मौसम अच्छा है", "hyp": "आज मौसम अच्छा है"},
]


@pytest.mark.parametrize("text,yes", [("1989", True), ("१९८९", True), ("೧೨", True), ("௩", True), ("٣", True),
                                      ("no digits", False), ("एक दो", False), ("", False), ("½", False)])
def test_has_digit_any_nd(text, yes):
    assert score.has_digit(text) is yes


def test_digit_free_subset_decided_by_reference_only():
    df = score.digit_free(DIGIT_ROWS)
    assert df["ids"] == ["hi/003"]
    assert df["pooled"]["n"] == 1 and df["pooled"]["wer"] == 0.0
    assert df["clips_by_group"] == {"hi": {"digit_free": 1, "all": 2}}
    # a hypothesis with digits does not move a clip out of the subset
    rows = [dict(DIGIT_ROWS[2], hyp="आज 2 मौसम")]
    assert score.digit_free(rows)["ids"] == ["hi/003"]


def test_digit_free_with_fixed_ids_scores_exactly_those():
    df = score.digit_free(DIGIT_ROWS, ids=["hi/003", "gu/001"])
    assert df["ids"] == ["gu/001", "hi/003"] and df["pooled"]["n"] == 2
