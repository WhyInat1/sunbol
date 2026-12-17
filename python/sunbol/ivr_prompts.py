"""Example data: short phone-menu (IVR) prompts in several languages, for trying text-to-speech.

    >>> from sunbol.ivr_prompts import PROMPTS
    >>> import sunbol
    >>> wav = sunbol.speak(PROMPTS["hi"]["welcome"], language="hi")

Amounts, dates and OTPs are written as people type them; the text engine reads
them aloud (lakh/crore, digit-by-digit OTPs). Illustrative only: no real
business, phone number or account appears here.
"""

from __future__ import annotations

from typing import Dict

__all__ = ["PROMPTS", "languages"]

PROMPTS: Dict[str, Dict[str, str]] = {
    "en": {
        "welcome": "Welcome. Please listen carefully, as our menu options have changed.",
        "menu": "For your account balance, press 1. To speak to someone, press 2.",
        "balance": "Your balance is ₹2,50,000.",
        "otp": "Your OTP is 482913. Do not share it with anyone.",
        "date": "Your next payment is due on 05/01/2027.",
        "goodbye": "Thank you for calling. Goodbye.",
    },
    "hi": {
        "welcome": "नमस्ते। कृपया ध्यान से सुनें।",
        "menu": "अपना बैलेंस जानने के लिए 1 दबाएँ। किसी से बात करने के लिए 2 दबाएँ।",
        "balance": "आपका बैलेंस ₹2,50,000 है।",
        "otp": "आपका OTP 482913 है। इसे किसी के साथ साझा न करें।",
        "date": "आपकी अगली किस्त 05/01/2027 को देय है।",
        "goodbye": "कॉल करने के लिए धन्यवाद।",
    },
    "mr": {
        "welcome": "नमस्कार. कृपया लक्षपूर्वक ऐका.",
        "balance": "तुमची शिल्लक ₹1,20,000 आहे.",
        "otp": "तुमचा OTP 482913 आहे.",
    },
    "kn": {
        "welcome": "ನಮಸ್ಕಾರ. ದಯವಿಟ್ಟು ಗಮನವಿಟ್ಟು ಕೇಳಿ.",
        "balance": "ನಿಮ್ಮ ಬ್ಯಾಲೆನ್ಸ್ ₹75,000.",
        "otp": "ನಿಮ್ಮ OTP 482913.",
    },
    "ta": {
        "welcome": "வணக்கம். தயவுசெய்து கவனமாகக் கேளுங்கள்.",
        "balance": "உங்கள் இருப்பு ₹15,000.",
        "otp": "உங்கள் OTP 482913.",
    },
    "te": {
        "welcome": "నమస్కారం. దయచేసి జాగ్రత్తగా వినండి.",
        "balance": "మీ బ్యాలెన్స్ ₹3,00,000.",
    },
    "ml": {
        "welcome": "നമസ്കാരം. ദയവായി ശ്രദ്ധിച്ച് കേൾക്കുക.",
        "balance": "നിങ്ങളുടെ ബാലൻസ് ₹40,000.",
    },
    "bn": {
        "welcome": "নমস্কার। অনুগ্রহ করে মন দিয়ে শুনুন।",
    },
    "gu": {
        "welcome": "નમસ્તે. કૃપા કરીને ધ્યાનથી સાંભળો.",
    },
}


def languages():
    return sorted(PROMPTS)
