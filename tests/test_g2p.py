"""Grapheme-to-phoneme for the light voices: English lexicon + fallback, Hindi rules; no espeak."""
import pytest

from sunbol.text.chunk import chunks, sentences
from sunbol.text.g2p import EnglishG2P, hindi_to_phonemes, hindi_word, letters_to_sound

LEX = {"hello": "həlˈO", "world": "wˈɜɹld", "read": {"DEFAULT": "ɹˈid", "VBD": "ɹˈɛd"}, "cat": "kˈæt", "Paris": "pˈɛɹɪs"}


def test_lexicon_lookup():
    g = EnglishG2P(lexicon=LEX)
    assert g("hello world") == "həlˈO wˈɜɹld"


def test_pos_dict_default():
    assert EnglishG2P(lexicon=LEX).word("read") == "ɹˈid"


def test_case_insensitive():
    g = EnglishG2P(lexicon=LEX)
    assert g.word("HELLO") == "həlˈO" and g.word("paris") == "pˈɛɹɪs"


@pytest.mark.parametrize("w,suffix", [("cats", "z"), ("catting", "ɪŋ"), ("catted", "d")])
def test_suffixes(w, suffix):
    assert EnglishG2P(lexicon=LEX).word(w).endswith(suffix)


def test_unknown_word_fallback_recorded():
    g = EnglishG2P(lexicon=LEX)
    p = g.word("zorblax")
    assert p and "ˈ" in p and g.unknown == ["zorblax"]


def test_punctuation_attached():
    assert EnglishG2P(lexicon=LEX)("hello, world!") == "həlˈO, wˈɜɹld!"


def test_hyphen():
    assert EnglishG2P(lexicon=LEX).word("hello-world") == "həlˈO wˈɜɹld"


@pytest.mark.parametrize("w", ["shop", "thing", "night", "quick", "phone", "box"])
def test_letters_to_sound_nonempty(w):
    assert letters_to_sound(w)


# Primary stress (ˈ) goes immediately before the first vowel symbol, after any onset consonants: the convention of the
# Kokoro lexicons (every stressed entry has ˈ before a vowel) and of letters_to_sound. The earlier expectations here
# ("ˈkəl", "ˈɡʰəɾ", ...) put ˈ before the onset consonant; they encoded the defect.
HI_VOWEL_START = frozenset("əaɪiʊueɛoɔ")
HI_WORDS = ["कल", "काम", "नमस्ते", "घर", "टमाटर", "पानी", "मेरी", "माँ", "बना", "रही", "पर", "प्रकाश", "स्त्री", "क्या",
            "कृपया", "दुकान", "भूख", "खेल", "पैसा", "रोटी", "मौसम", "संबंध", "गंगा", "हैं", "हूँ", "मैं", "पड़ा", "ढूँढ़ना",
            "ख़बर", "ज़रूरी", "फ़ोन", "दुःख", "स्टेशन", "ट्रेन", "विद्यालय", "क", "आज", "ईश्वर", "अंग्रेज़ी", "इसलिए",
            "उठो", "ऊपर", "एक", "ऐसा", "ओर", "औरत", "अच्छा", "ऋषि"]


def _rule_holds(ph):
    k = ph.index("ˈ")
    return ph.count("ˈ") == 1 and ph[k + 1] in HI_VOWEL_START and not (set(ph[:k]) & HI_VOWEL_START)


@pytest.mark.parametrize("dev,ph", [("कल", "kˈəl"), ("काम", "kˈaːm"), ("नमस्ते", "nˈəməsteː"), ("घर", "ɡʰˈəɾ"),
                                    ("टमाटर", "ʈˈəmaːʈəɾ"), ("पानी", "pˈaːniː"), ("मेरी", "mˈeːɾiː"),
                                    ("प्रकाश", "pɾˈəkaːʃ"), ("क्या", "kjˈaː"), ("कृपया", "kɾˈɪpjaː")])
def test_hindi_words(dev, ph):
    assert hindi_word(dev) == ph


@pytest.mark.parametrize("w", HI_WORDS)
def test_hindi_stress_is_right_before_the_first_vowel(w):
    """Every Hindi word with a vowel: exactly one ˈ, the next symbol is a vowel, and no vowel comes before it."""
    assert _rule_holds(hindi_word(w)), hindi_word(w)


@pytest.mark.parametrize("dev,ph", [("आज", "ˈaːʤ"), ("ईश्वर", "ˈiːʃʋəɾ"), ("अंग्रेज़ी", "ˈəŋɡɾeːziː"), ("एक", "ˈeːk"),
                                    ("औरत", "ˈɔːɾət"), ("उठो", "ˈʊʈʰoː")])
def test_hindi_vowel_initial_words_unchanged(dev, ph):
    assert hindi_word(dev) == ph


def test_hindi_word_without_a_vowel_has_no_stress():
    assert "ˈ" not in hindi_word("क्")


def test_hindi_sentence_follows_the_stress_rule():
    out = hindi_to_phonemes("कृपया मुझे स्टेशन का रास्ता बताइए। मेरी माँ घर पर रही।")
    words = [t.strip(".,") for t in out.split()]
    assert words and all(_rule_holds(t) for t in words if t)
    assert not any(t.startswith("ˈ") and t[1] not in HI_VOWEL_START for t in words if len(t) > 1)


def test_hindi_nasal_final():
    assert hindi_word("हैं").endswith("̃")


def test_hindi_nasal_assimilation():
    assert "m" in hindi_word("संबंध") and "ŋ" in hindi_word("गंगा")


def test_hindi_retroflex_kept():
    assert "ʈ" in hindi_word("टीका") and "ɖ" in hindi_word("डाक") and "ɽ" in hindi_word("पड़ा")


def test_hindi_sentence_danda():
    out = hindi_to_phonemes("मैं घर जा रहा हूँ।")
    assert out.endswith(".") and "।" not in out


def test_hindi_mixed_latin():
    assert hindi_to_phonemes("मेरा phone") .split()[-1]


def test_no_espeak_anywhere():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "python" / "sunbol"
    for p in root.rglob("*.py"):
        src = p.read_text("utf-8").lower()
        assert "import espeak" not in src and "phonemizer" not in src and "misaki.espeak" not in src


@pytest.mark.parametrize("text,n", [("One. Two! Three?", 3), ("एक। दो। तीन।", 3), ("Mr. Rao 3.5 kg.", 2),
                                    ("No end", 1), ("", 0), ("Wait… what?", 2)])
def test_sentences(text, n):
    assert len(sentences(text)) == n


def test_chunks_respect_limit():
    text = "word " * 200
    out = chunks(text, max_chars=50)
    assert all(len(c) <= 50 for c in out) and " ".join(out).split() == text.split()


def test_chunks_split_on_clauses():
    text = "पहला हिस्सा बहुत लंबा है और दूसरा हिस्सा भी काफ़ी लंबा है लेकिन तीसरा छोटा है"
    out = chunks(text, max_chars=40)
    assert len(out) >= 2 and all(len(c) <= 40 for c in out)
