"""Code-mix layer (model-free): Hinglish detection, Roman output, xlit fallback, Kanglish/Tanglish preview."""
import pytest

from sunbol import codemix as C
from sunbol.text.translit import romanize, romanize_word, to_devanagari


class FakeXlit:
    def __init__(self):
        self.seen = []

    def to_roman(self, words, language):
        self.seen.append((list(words), language))
        return ["X" + str(i) for i, _ in enumerate(words)]


class BrokenXlit:
    def to_roman(self, words, language):
        raise RuntimeError("boom")


class ShortXlit:
    def to_roman(self, words, language):
        return []


MIXED_HI = [
    "कल मेरी मीटिंग है ऑफिस में",
    "प्लीज मुझे कॉल करो",
    "मेरा लैपटॉप और फोन दोनों खराब हैं",
    "आज टीम का प्रोजेक्ट रिपोर्ट भेजना है",
    "सॉरी मैं लेट हो गया ट्रैफिक बहुत था",
    "ओके थैंक्स मैं चेक करता हूँ",
    "डॉक्टर ने मेडिसिन लिखी है",
    "ऑनलाइन पेमेंट कर दो",
]
PURE_HI = [
    "मैं कल बाज़ार जाऊँगा",
    "आज मौसम बहुत अच्छा है",
    "उसने मुझे एक किताब दी",
    "हम सब मिलकर खाना खाएँगे",
    "नदी के किनारे पेड़ हैं",
    "बच्चे खेल रहे हैं",
    "माँ ने खाना बनाया",
    "यह रास्ता लंबा है",
]


@pytest.mark.parametrize("s", MIXED_HI)
def test_hinglish_detected(s):
    assert C.is_code_mixed(s, "hi")[0]


@pytest.mark.parametrize("s", PURE_HI)
def test_pure_hindi_not_mixed(s):
    assert not C.is_code_mixed(s, "hi")[0]


@pytest.mark.parametrize("s", MIXED_HI)
def test_auto_writes_roman(s):
    out, ws, roman = C.apply_script(s, "hi", "auto", xlit=None)
    assert roman
    assert not any("ऀ" <= ch <= "ॿ" for ch in out)
    assert [w["code"] for w in ws] == ["xlit_unavailable"]


@pytest.mark.parametrize("s", PURE_HI)
def test_auto_keeps_pure_hindi_native(s):
    out, ws, roman = C.apply_script(s, "hi", "auto")
    assert out == s and not roman and ws == []


@pytest.mark.parametrize("s", MIXED_HI)
def test_native_forces_native(s):
    out, ws, roman = C.apply_script(s, "hi", "native")
    assert out == s and not roman and ws == []


@pytest.mark.parametrize("s", PURE_HI)
def test_roman_forces_roman(s):
    out, ws, roman = C.apply_script(s, "hi", "roman")
    assert roman and out.isascii()


def test_english_words_get_english_spelling():
    out, _, _ = C.apply_script("कल मेरी मीटिंग है ऑफिस में", "hi", "auto")
    assert "meeting" in out.split() and "office" in out.split()


def test_xlit_used_for_hindi_words():
    x = FakeXlit()
    out, ws, roman = C.apply_script("कल मेरी मीटिंग है ऑफिस में", "hi", "auto", xlit=x)
    assert roman and ws == []
    words, lang = x.seen[0]
    assert lang == "hi" and "मीटिंग" not in words and "कल" in words
    assert out.split()[2] == "meeting"


@pytest.mark.parametrize("bad", [BrokenXlit(), ShortXlit()])
def test_bad_xlit_falls_back_with_warning(bad):
    out, ws, roman = C.apply_script("प्लीज मुझे कॉल करो", "hi", "auto", xlit=bad)
    assert roman and [w["code"] for w in ws] == ["xlit_unavailable"]


def test_punctuation_kept():
    out, _, _ = C.apply_script("प्लीज, मुझे कॉल करो।", "hi", "auto")
    assert out.startswith("please,") and out.endswith(".")


def test_english_language_untouched():
    assert C.apply_script("hello", "en", "roman") == ("hello", [], False)


def test_empty_untouched():
    assert C.apply_script("   ", "hi", "roman")[0] == "   "


KN_MIXED = "ನಾಳೆ ಮೀಟಿಂಗ್ ಇದೆ ಆಫೀಸ್ ಅಲ್ಲಿ"
TA_MIXED = "நாளைக்கு மீட்டிங் இருக்கு ஆபீஸ் ல"


@pytest.mark.parametrize("lang,s", [("kn", KN_MIXED), ("ta", TA_MIXED)])
def test_preview_off_by_default(lang, s):
    out, ws, roman = C.apply_script(s, lang, "auto")
    assert out == s and not roman
    assert [w["code"] for w in ws] == ["codemix_preview_off"]
    assert C.PREVIEW_LANGUAGES[lang] in ws[0]["message"]


@pytest.mark.parametrize("lang,s", [("kn", KN_MIXED), ("ta", TA_MIXED)])
def test_preview_on(lang, s):
    out, ws, roman = C.apply_script(s, lang, "auto", preview=True)
    assert roman and "meeting" in out and "office" in out


@pytest.mark.parametrize("lang,s", [("kn", "ನಾನು ಮನೆಗೆ ಹೋಗುತ್ತೇನೆ"), ("ta", "நான் வீட்டுக்கு போகிறேன்")])
def test_preview_pure_no_warning(lang, s):
    assert C.apply_script(s, lang, "auto") == (s, [], False)


def test_other_language_auto_untouched():
    s = "আমি বাড়ি যাচ্ছি"
    assert C.apply_script(s, "bn", "auto") == (s, [], False)


def test_other_language_roman_fallback():
    out, ws, roman = C.apply_script("আমি বাড়ি", "bn", "roman")
    assert roman and out.isascii() and ws[0]["code"] == "xlit_unavailable"


def test_lexicon_sizes():
    assert len(C.english_words("hi")) >= 200
    assert len(C.english_words("kn")) >= 80 and len(C.english_words("ta")) >= 80
    assert C.english_words("xx") == {}


def test_lexicon_values_ascii():
    for lang in ("hi", "kn", "ta"):
        for k, v in C.english_words(lang).items():
            assert v.isascii() and v and not k.isascii()


def test_script_modes():
    assert C.SCRIPT_MODES == ("auto", "native", "roman")


# ------------------------------------------------------------------ letter-by-letter romanisation


@pytest.mark.parametrize("dev,rom", [
    ("मेरा", "mera"), ("नाम", "naam"), ("है", "hai"), ("काम", "kaam"), ("समझना", "samajhna"), ("कमरा", "kamra"),
    ("करना", "karna"), ("अपना", "apna"), ("कल", "kal"), ("क्या", "kya"), ("आप", "aap"), ("ठीक", "theek"),
    ("हैं", "hain"), ("न", "na"), ("किताब", "kitaab"), ("ज़िंदगी", "zindgi"), ("बहुत", "bahut"), ("घर", "ghar"),
    ("पानी", "paani"), ("दिल", "dil"), ("मैं", "main"), ("सब", "sab"), ("बात", "baat"), ("चलो", "chalo"),
])
def test_romanize_hindi(dev, rom):
    assert romanize_word(dev, "hi") == rom


@pytest.mark.parametrize("txt,rom", [("ನನ್ನ ಹೆಸರು", "nanna hesaru"), ("ಮನೆ", "mane")])
def test_romanize_kannada_keeps_vowels(txt, rom):
    assert romanize(txt, "kn") == rom


def test_romanize_tamil():
    assert romanize("வணக்கம்", "ta") == "vanakkam"


def test_romanize_passthrough_and_danda():
    assert romanize("hello मेरा।", "hi") == "hello mera."


def test_to_devanagari_offsets():
    assert to_devanagari("ಕ") == "क" and to_devanagari("க") == "क" and to_devanagari("ক") == "क"


def test_anusvara_before_labial():
    assert romanize_word("संबंध", "hi").startswith("sam")


def test_gya_conjunct():
    assert romanize_word("ज्ञान", "hi") == "gyaan"
