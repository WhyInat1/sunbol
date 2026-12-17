"""Indian text engine for TTS: rupees in lakh/crore, dates, OTPs, number words per language."""
import pytest

from sunbol.text import numwords as N
from sunbol.text.normalize import normalize


def n(text, lang="en"):
    return normalize(text, lang).text


# ---------------------------------------------------------- the headline example (v0.1 spec section 3)
def test_spec_example():
    assert n("₹2,50,000") == "two lakh fifty thousand rupees"


@pytest.mark.parametrize("text,exp", [
    ("₹1", "one rupee"), ("₹2", "two rupees"), ("₹100", "one hundred rupees"), ("₹1,000", "one thousand rupees"),
    ("₹1,00,000", "one lakh rupees"), ("₹10,00,000", "ten lakh rupees"), ("₹1,00,00,000", "one crore rupees"),
    ("₹2,50,00,000", "two crore fifty lakh rupees"), ("₹12.50", "twelve rupees and fifty paise"),
    ("₹0.01", "zero rupees and one paisa"), ("₹99.5", "ninety-nine rupees and fifty paise"),
    ("Rs. 500", "five hundred rupees"), ("Rs 500", "five hundred rupees"), ("INR 750", "seven hundred and fifty rupees"),
    ("rs.20", "twenty rupees"), ("500 rupees", "five hundred rupees"), ("₹ 1,234", "one thousand two hundred and thirty-four rupees"),
])
def test_rupees_en(text, exp):
    assert n(text) == exp


@pytest.mark.parametrize("text,exp", [
    ("₹2,50,000", "दो लाख पचास हज़ार रुपये"), ("₹1", "एक रुपया"), ("₹1,00,00,000", "एक करोड़ रुपये"),
    ("₹5.25", "पाँच रुपये और पच्चीस पैसे"), ("१२३ रुपये", "एक सौ तेईस रुपये"),
])
def test_rupees_hi(text, exp):
    assert n(text, "hi") == exp


@pytest.mark.parametrize("lang,exp", [
    ("mr", "दोन लाख पन्नास हजार रुपये"), ("kn", "ಎರಡು ಲಕ್ಷ ಐವತ್ತು ಸಾವಿರ ರೂಪಾಯಿ"),
    ("ta", "இரண்டு லட்சம் ஐம்பது ஆயிரம் ரூபாய்"), ("te", "రెండు లక్షల యాభై వేల రూపాయలు"),
    ("ml", "രണ്ട് ലക്ഷം അമ്പത് ആയിരം രൂപ"),
])
def test_rupees_other_languages(lang, exp):
    out = n("₹2,50,000", lang)
    assert out.split()[0] == exp.split()[0] and out.endswith(exp.split()[-1])


@pytest.mark.parametrize("text,exp", [
    ("Your OTP is 4829.", "Your OTP is four eight two nine."),
    ("OTP: 482913", "OTP: four eight two nine one three"),
    ("otp 1234", "otp one two three four"),
    ("PIN 560001", "PIN five six zero zero zero one"),
    ("code 998877", "code nine nine eight eight seven seven"),
])
def test_otp_en(text, exp):
    assert n(text) == exp


def test_otp_hi():
    assert n("आपका OTP 482913 है", "hi") == "आपका OTP चार आठ दो नौ एक तीन है"


def test_otp_hi_word():
    assert "चार आठ दो नौ" in n("ओटीपी 4829", "hi")


@pytest.mark.parametrize("text,exp", [
    ("Call 98450 12345", "Call nine eight four five zero one two three four five"),
    ("9845012345", "nine eight four five zero one two three four five"),
    ("+91 9845012345", "plus nine one, nine eight four five zero one two three four five"),
])
def test_phone_en(text, exp):
    assert n(text) == exp


@pytest.mark.parametrize("text,exp", [
    ("12/03/2026", "twelfth March two thousand twenty-six"),
    ("1-1-2000", "first January two thousand"),
    ("31.12.1999", "thirty-first December nineteen ninety-nine"),
    ("05/01/2027", "fifth January two thousand twenty-seven"),
    ("22/02/1905", "twenty-second February nineteen oh five"),
])
def test_dates_en(text, exp):
    assert n(text) == exp


def test_date_hi():
    assert n("12/03/2026 को", "hi") == "बारह मार्च दो हज़ार छब्बीस को"


@pytest.mark.parametrize("lang,month", [("kn", "ಮಾರ್ಚ್"), ("ta", "மார்ச்"), ("te", "మార్చి"), ("ml", "മാർച്ച്"),
                                        ("mr", "मार्च")])
def test_date_month_names(lang, month):
    assert month in n("12/03/2026", lang)


def test_invalid_date_left_alone():
    assert "13" not in n("45/13/2026") or "forty" in n("45/13/2026")


@pytest.mark.parametrize("text,exp", [("50%", "fifty percent"), ("3.5%", "three point five percent"),
                                      ("100 %", "one hundred percent")])
def test_percent(text, exp):
    assert n(text) == exp


def test_percent_kannada_prefix():
    assert n("5%", "kn") == "ಶೇಕಡಾ ಐದು"


@pytest.mark.parametrize("text,exp", [("3.14", "three point one four"), ("0.5", "zero point five")])
def test_decimals(text, exp):
    assert n(text) == exp


@pytest.mark.parametrize("text,exp", [("1,000,000", "ten lakh"), ("12,34,567", "twelve lakh thirty-four thousand five hundred and sixty-seven")])
def test_grouped(text, exp):
    assert n(text) == exp


def test_long_digit_run_is_digitwise():
    assert n("1234567") == "one two three four five six seven"


@pytest.mark.parametrize("text,exp", [("7 cats", "seven cats"), ("year 2026", "year two thousand and twenty-six"),
                                      ("0", "zero"), ("15", "fifteen"), ("101", "one hundred and one")])
def test_plain_numbers(text, exp):
    assert n(text) == exp


def test_indian_digits_folded():
    assert n("२५", "hi") == "पच्चीस"
    assert n("೨೫", "kn") == "ಇಪ್ಪತ್ತೈದು"


def test_text_without_numbers_unchanged():
    assert n("Hello, world!") == "Hello, world!"


def test_whitespace_collapsed():
    assert n("a   b") == "a b"


@pytest.mark.parametrize("lang", ["gu", "bn", "pa", "or", "as", "ur", "sa", "ne", "kok", "sat", "mni"])
def test_unsupported_language_keeps_digits_with_warning(lang):
    r = normalize("₹500 and 42", lang)
    assert "500" in r.text and "42" in r.text
    assert [w["code"] for w in r.warnings] == ["number_words_unavailable"]


@pytest.mark.parametrize("lang", ["gu", "bn", "pa", "ur", "or", "as", "ne", "sa"])
def test_digitwise_otp_for_digit_languages(lang):
    r = normalize("OTP 4829", lang)
    assert "4829" not in r.text


def test_empty():
    assert normalize("", "en").text == ""


# ---------------------------------------------------------- number words


HI_SAMPLES = {0: "शून्य", 1: "एक", 11: "ग्यारह", 19: "उन्नीस", 21: "इक्कीस", 29: "उनतीस", 35: "पैंतीस", 49: "उनचास",
              55: "पचपन", 67: "सड़सठ", 79: "उन्यासी", 89: "नवासी", 99: "निन्यानबे", 100: "एक सौ", 101: "एक सौ एक",
              1000: "एक हज़ार", 100000: "एक लाख", 10000000: "एक करोड़", 250000: "दो लाख पचास हज़ार"}


@pytest.mark.parametrize("num,words", list(HI_SAMPLES.items()))
def test_hindi_cardinals(num, words):
    assert N.cardinal(num, "hi") == words


EN_SAMPLES = {0: "zero", 13: "thirteen", 20: "twenty", 21: "twenty-one", 99: "ninety-nine", 100: "one hundred",
              115: "one hundred and fifteen", 1000: "one thousand", 1001: "one thousand and one",
              100000: "one lakh", 123456: "one lakh twenty-three thousand four hundred and fifty-six",
              10000000: "one crore", 1000000000: "one hundred crore"}


@pytest.mark.parametrize("num,words", list(EN_SAMPLES.items()))
def test_english_cardinals(num, words):
    assert N.cardinal(num, "en") == words


@pytest.mark.parametrize("num,words", [(21, "ಇಪ್ಪತ್ತೊಂದು"), (23, "ಇಪ್ಪತ್ಮೂರು"), (24, "ಇಪ್ಪತ್ನಾಲ್ಕು"), (25, "ಇಪ್ಪತ್ತೈದು"),
                                       (26, "ಇಪ್ಪತ್ತಾರು"), (27, "ಇಪ್ಪತ್ತೇಳು"), (28, "ಇಪ್ಪತ್ತೆಂಟು"), (30, "ಮೂವತ್ತು"),
                                       (99, "ತೊಂಬತ್ತೊಂಬತ್ತು"), (500, "ಐನೂರು"), (1000, "ಒಂದು ಸಾವಿರ")])
def test_kannada(num, words):
    assert N.cardinal(num, "kn") == words


@pytest.mark.parametrize("num,words", [(21, "இருபத்தி ஒன்று"), (90, "தொண்ணூறு"), (91, "தொண்ணூற்றி ஒன்று"),
                                       (100, "நூறு"), (105, "நூற்றி ஐந்து"), (1000, "ஆயிரம்")])
def test_tamil(num, words):
    assert N.cardinal(num, "ta") == words


@pytest.mark.parametrize("num,words", [(21, "ఇరవై ఒకటి"), (100, "వంద"), (200, "రెండు వందలు"), (1000, "వెయ్యి"),
                                       (2000, "రెండు వేలు"), (100000, "లక్ష")])
def test_telugu(num, words):
    assert N.cardinal(num, "te") == words


@pytest.mark.parametrize("num,words", [(21, "ഇരുപത്തി ഒന്ന്"), (100, "നൂറ്"), (1000, "ആയിരം"), (1001, "ആയിരത്തി ഒന്ന്")])
def test_malayalam(num, words):
    assert N.cardinal(num, "ml") == words


@pytest.mark.parametrize("num,words", [(100, "शंभर"), (200, "दोनशे"), (19, "एकोणीस"), (1000, "एक हजार")])
def test_marathi(num, words):
    assert N.cardinal(num, "mr") == words


@pytest.mark.parametrize("lang", ["en", "hi", "mr", "kn", "ta", "te", "ml"])
@pytest.mark.parametrize("num", [0, 1, 7, 10, 11, 19, 20, 42, 99, 100, 101, 999, 1000, 12345, 100000, 9999999, 10 ** 7, 123456789])
def test_cardinal_total(lang, num):
    w = N.cardinal(num, lang)
    assert w and not any(ch.isdigit() for ch in w)


@pytest.mark.parametrize("lang", ["en", "hi"])
def test_negative(lang):
    assert N.cardinal(-5, lang).split()[0] in ("minus", "माइनस")


def test_cardinal_unsupported_is_none():
    assert N.cardinal(5, "gu") is None
    assert N.supported("hi") and not N.supported("gu")


@pytest.mark.parametrize("lang", N.digit_languages())
def test_digits_all(lang):
    out = N.digits("0123456789", lang)
    assert len(out.split()) >= 10


def test_digits_unknown_language():
    assert N.digits("12", "sat") is None


@pytest.mark.parametrize("num,word", [(1, "first"), (2, "second"), (3, "third"), (5, "fifth"), (8, "eighth"),
                                      (9, "ninth"), (12, "twelfth"), (20, "twentieth"), (21, "twenty-first"),
                                      (30, "thirtieth"), (31, "thirty-first"), (4, "fourth")])
def test_ordinal(num, word):
    assert N.ordinal_en(num) == word


@pytest.mark.parametrize("y,w", [(2026, "two thousand twenty-six"), (2000, "two thousand"), (1994, "nineteen ninety-four"),
                                 (1905, "nineteen oh five"), (1900, "one thousand nine hundred")])
def test_year(y, w):
    assert N.year(y, "en") == w
