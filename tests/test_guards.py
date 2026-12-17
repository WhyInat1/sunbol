"""Output guards: control tokens, decoder loops, impossible word counts."""
import pytest

from sunbol.guards import CONTROL_TOKENS, MAX_WORDS_PER_SECOND, cap_words, strip_control_tokens, trim_repetition


@pytest.mark.parametrize("tok", CONTROL_TOKENS)
def test_known_tokens_stripped(tok):
    assert strip_control_tokens(f"a {tok} b") == "a b"


@pytest.mark.parametrize("s,exp", [("<|en|> hello", "hello"), ("<|hi|>नमस्ते", "नमस्ते"), ("<|0.00|> hi <|1.20|>", "hi"),
                                   ("▁नमस्ते▁दुनिया", "नमस्ते दुनिया")])
def test_whisper_tokens(s, exp):
    assert strip_control_tokens(s) == exp


@pytest.mark.parametrize("s", ["I <3 you", "a < b > c", "<tag>", "x <|notatoken word|> y"])
def test_real_text_kept(s):
    assert strip_control_tokens(s) == " ".join(s.split())


def test_repetition_trimmed():
    w = "हाँ " * 10
    out, ch = trim_repetition(w.split())
    assert ch and out == ["हाँ"] * 3


def test_ngram_loop_trimmed():
    w = ("thank you " * 8 + "bye").split()
    out, ch = trim_repetition(w)
    assert ch and out == "thank you thank you thank you bye".split()


def test_three_repeats_kept():
    w = "no no no".split()
    assert trim_repetition(w) == (w, False)


def test_no_loop():
    w = "a b c d e f".split()
    assert trim_repetition(w) == (w, False)


def test_cap_words():
    out, capped = cap_words(["w"] * 100, 2.0)
    assert capped and len(out) == int(MAX_WORDS_PER_SECOND * 2) + 1


def test_cap_words_short_audio_floor():
    out, capped = cap_words(["w"] * 4, 0.1)
    assert not capped


def test_cap_words_ok():
    assert cap_words(["a", "b"], 1.0) == (["a", "b"], False)
