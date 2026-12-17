"""Speech-to-text: audio in, text plus honest flags out.

Pipeline: argument checks (speed first, before any audio is read or model is
loaded) -> decode -> undo a known speed-up -> Silero VAD -> language ->
IndicConformer (Indian languages) or Whisper (English) per chunk -> guards ->
script mode (Hinglish in Roman letters) -> Result.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import models
from .audio import MIN_AUDIO_SECONDS, SAMPLE_RATE, MAX_AUDIO_SECONDS, check_audio_reference, is_digital_silence, load_audio
from .codemix import SCRIPT_MODES, apply_script
from .errors import InvalidArgument, ModelUnavailable, SunbolError
from .guards import cap_words, strip_control_tokens, trim_repetition
from .languages import INDIAN, LANGUAGES, normalise_code
from .speed import SpeedSetting, estimate_speed, make_setting, undo_speed
from .vad import Chunk, EnergyVad, VadSettings, pack_chunks, speech_segments

__all__ = ["Result", "Transcriber", "transcribe", "ENGLISH_GATE", "LID_PRIORS"]

ENGLISH_GATE = 0.95  # P(English) needed to route to the English engine when both engines are present
LID_SPEECH_S = 20.0  # seconds of speech used to pick the language
LID_TEMPERATURE = 0.02
LOW_LANGUAGE_CONFIDENCE = 0.6
# Whisper no-speech guard (sunbol/stt/whisper.py keep_segment). None = off. WHISPER_NO_SPEECH_MAX may only be set by
# the pre-registered development procedure (eval/whisper_guard_dev.py on eval/data/dev_nospeech.json and FLEURS en
# validation rows 1-50), never from an evaluation result.
# No guard for v0.1: that procedure (RC-1 ruling Addendum 4) found no qualifying value on dev data.
WHISPER_NO_SPEECH_MAX: Optional[float] = None
# Fixed off for v0.1 (RC-1 ruling Addendum 4): on the default path (timestamps off) it would need word alignment,
# which makes Whisper invent text after the last word, differently on each run.
WHISPER_MIN_WORD_PROB: Optional[float] = None
# Whisper segment log-probability guard (RC-2 ruling F11): a whole Whisper segment is dropped when its avg_logprob is
# below this. Works with timestamps on and off, without word alignment. None = off. Only the pre-registered
# development procedure (eval/whisper_guard_dev.py, f11-* commands, on eval/data/dev_nospeech.json and FLEURS en
# validation rows 1-50, clean and at 10 dB) may set it, never from an evaluation result.
# No guard for v0.1: that procedure (RC-2 ruling F11) found no value on dev data that passes its acceptance rule.
WHISPER_MIN_AVG_LOGPROB: Optional[float] = None
# IndicConformer low-confidence guard: one decode call's text and words are dropped when every word's confidence
# (mean best-token probability over its frames) is below this. None = off. Only the pre-registered development
# procedure (eval/indic_guard_dev.py, RC-1 ruling Addendum 1 F10) may set it; 0.6 confirmed in RC-1 ruling Addendum 4.
# chosen on dev data (eval/data/dev_nospeech.json selection set + FLEURS validation rows 1-10 of hi kn ta te bn mr), see RC-1 ruling Addendum 1 F10
INDIC_MIN_WORD_CONF: Optional[float] = 0.6
UNSURE_DROPPED = "unsure_output_dropped"
_MEASURED = {c for c, l in LANGUAGES.items() if l.measured}


def _prior(lang: str) -> float:
    """Language prior added to the slice score: Hindi 0, Urdu -0.06 (same speech, other script),
    other measured languages -0.03, unmeasured -0.08."""
    if lang == "hi":
        return 0.0
    if lang == "ur":
        return -0.06
    return -0.03 if lang in _MEASURED else -0.08


LID_PRIORS = {c: _prior(c) for c in INDIAN}


class Result(dict):
    """Transcription result with both attribute and dict access."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __repr__(self) -> str:
        return f"Result(text={self.get('text')!r}, language={self.get('language')!r}, warnings={[w['code'] for w in self.get('warnings', [])]})"


def _add_warning(ws: List[dict], code: str, message: str, **extra: Any) -> None:
    if any(w["code"] == code for w in ws):
        return
    w = {"code": code, "message": message}
    w.update(extra)
    ws.append(w)


class Transcriber:
    """Reusable transcriber. Models load lazily on first use and stay loaded.

    Options (all optional): language, script, speed, speed_kind, timestamps (call
    defaults); codemix_preview (Kanglish/Tanglish preview, default False);
    threads; max_seconds. Engines can be injected for testing: vad, indic,
    english, lid, xlit.
    """

    def __init__(
        self,
        *,
        language: str = "auto",
        script: str = "auto",
        speed: Any = "off",
        speed_kind: str = "auto",
        timestamps: bool = False,
        codemix_preview: bool = False,
        threads: Optional[int] = None,
        max_seconds: float = MAX_AUDIO_SECONDS,
        vad: Any = None,
        indic: Any = None,
        english: Any = None,
        lid: Any = None,
        xlit: Any = None,
    ) -> None:
        # evaluation only: allows speed="auto"; never set by the CLI or server
        self._speed_auto_eval = False
        # validate the defaults now so a bad option fails at construction
        make_setting(speed, speed_kind, allow_auto=False)
        self._defaults = {
            "language": normalise_code(language),
            "script": _check_script(script),
            "speed": speed,
            "speed_kind": speed_kind,
            "timestamps": bool(timestamps),
        }
        self.codemix_preview = bool(codemix_preview)
        self.threads = threads
        self.max_seconds = float(max_seconds)
        self._vad = vad
        self._indic = indic
        self._english = english
        self._lid = lid
        self._xlit = xlit
        self._xlit_tried = xlit is not None
        self._injected = {"indic": indic is not None, "english": english is not None, "lid": lid is not None}
        self._lock = threading.RLock()
        self._vad_fallback = False

    # ------------------------------------------------------------------ engines
    def _get_vad(self):
        with self._lock:
            if self._vad is None:
                try:
                    from .vad import SileroVad

                    path = models.ensure("silero-vad") / "silero_vad.onnx"
                    self._vad = SileroVad(str(path))
                except SunbolError:
                    self._vad = EnergyVad()
                    self._vad_fallback = True
                except Exception:
                    self._vad = EnergyVad()
                    self._vad_fallback = True
            return self._vad

    def _indic_ready(self) -> bool:
        if self._injected["indic"] or self._indic is not None:
            return True
        return models.usable("indicconformer-600m")

    def _english_ready(self) -> bool:
        if self._injected["english"] or self._english is not None:
            return True
        from .stt.whisper import whisper_available

        return whisper_available() and models.usable("whisper-large-v3-turbo")

    def _lid_ready(self) -> bool:
        if self._injected["lid"] or self._lid is not None:
            return True
        from .stt.whisper import whisper_available

        return whisper_available() and models.usable("whisper-tiny")

    def _get_indic(self):
        with self._lock:
            if self._indic is None:
                from .stt.indicconformer import IndicConformer

                self._indic = IndicConformer(models.ensure("indicconformer-600m"), threads=self.threads)
            return self._indic

    def _get_english(self):
        with self._lock:
            if self._english is None:
                from .stt.whisper import WhisperEngine, whisper_available

                if not whisper_available():
                    raise ModelUnavailable(
                        "English speech-to-text needs the Whisper engine, which is not installed",
                        hint="pip install \"sunbol[whisper]\"",
                        param="language",
                    )
                self._english = WhisperEngine(models.ensure("whisper-large-v3-turbo"), threads=self.threads)
            return self._english

    def _get_lid(self):
        with self._lock:
            if self._lid is None:
                from .stt.whisper import WhisperEngine

                self._lid = WhisperEngine(models.ensure("whisper-tiny"), threads=self.threads)
            return self._lid

    def _get_xlit(self):
        with self._lock:
            if not self._xlit_tried:
                self._xlit_tried = True
                try:
                    from .xlit import load_default

                    self._xlit = load_default()
                except Exception:
                    self._xlit = None
            return self._xlit

    # ------------------------------------------------------------------ API
    def check_args(
        self,
        *,
        language: Any = None,
        script: Any = None,
        speed: Any = None,
        speed_kind: Any = None,
    ) -> Tuple[str, str, SpeedSetting, Any]:
        """Validate call arguments without touching audio or models. Speed is checked first."""
        d = self._defaults
        setting, raw = make_setting(
            d["speed"] if speed is None else speed,
            d["speed_kind"] if speed_kind is None else speed_kind,
            allow_auto=self._speed_auto_eval,
        )
        lang = normalise_code(d["language"] if language is None else language)
        scr = _check_script(d["script"] if script is None else script)
        return lang, scr, setting, raw

    def transcribe(
        self,
        audio: Any,
        *,
        language: Any = None,
        script: Any = None,
        speed: Any = None,
        speed_kind: Any = None,
        timestamps: Optional[bool] = None,
    ) -> Result:
        lang, scr, setting, raw_speed = self.check_args(
            language=language, script=script, speed=speed, speed_kind=speed_kind
        )
        ts = self._defaults["timestamps"] if timestamps is None else bool(timestamps)
        check_audio_reference(audio)
        # refuse early, before decoding, when the needed engine cannot be used
        if lang in INDIAN and not self._indic_ready():
            self._raise_indic_unavailable(lang)
        if lang == "en" and not self._english_ready():
            self._get_english()  # raises the precise reason
        if lang == "auto" and not (self._indic_ready() or self._english_ready()):
            raise ModelUnavailable(
                "no speech-to-text engine is available",
                hint="pip install \"sunbol[whisper]\" for English; Indian languages need the IndicConformer model",
                param="language",
            )

        warnings: List[dict] = []
        decoded = load_audio(audio, max_seconds=self.max_seconds)
        warnings.extend(decoded.warnings)
        samples = decoded.samples
        duration = len(samples) / SAMPLE_RATE
        speed_info = setting.as_dict()

        def empty(code: str, message: str) -> Result:
            _add_warning(warnings, code, message)
            return self._result("", lang if lang != "auto" else None, 0.0, [], [] if ts else None, warnings,
                                speed_info, duration, None)

        if duration < MIN_AUDIO_SECONDS:
            return empty("too_short", "the audio is shorter than 20 ms")
        if is_digital_silence(samples):
            return empty("silence", "the audio is silent")

        factor = 1.0
        if raw_speed == "auto":  # evaluation switch only
            est = estimate_speed(samples)
            setting = SpeedSetting(est, setting.kind, "estimate")
            _add_warning(warnings, "speed_detected", f"estimated speed-up {est:.2f}x (evaluation only)")
        if setting.active:
            samples, kind = undo_speed(samples, setting)
            factor = float(setting.value)
            speed_info = setting.as_dict(kind)

        vad = self._get_vad()
        if self._vad_fallback:
            _add_warning(warnings, "vad_fallback", "the Silero VAD model is not available; using a simpler energy detector")
        probs = vad.probabilities(samples)
        segs = speech_segments(probs, len(samples), VadSettings())
        if not segs:
            return empty("no_speech", "no speech was found in the audio")

        # ---- language
        lang_conf = 1.0
        cached: Dict[int, np.ndarray] = {}
        if lang == "auto":
            lang, lang_conf, cached = self._detect_language(samples, segs, probs, warnings)
            if lang_conf < LOW_LANGUAGE_CONFIDENCE:
                _add_warning(warnings, "low_confidence",
                             f"not sure about the language (confidence {lang_conf:.2f}); pass language= to pin it",
                             language_confidence=round(lang_conf, 3))
        engine_name = "whisper" if lang == "en" else "indicconformer"
        if engine_name == "indicconformer" and not self._injected["indic"] and models.spec("indicconformer-600m").dev_mirror:
            warnings.append(dict(models.DEV_MIRROR_WARNING))

        # ---- decode chunks
        limit = 30.0 if engine_name == "whisper" else 25.0
        if engine_name == "whisper":
            eng = self._get_english()
            limit = float(getattr(eng, "max_chunk_s", 30.0))
        else:
            eng = self._get_indic()
            limit = float(getattr(eng, "max_chunk_s", 25.0))
        chunks = pack_chunks(segs, probs, limit)
        if any(c.forced for c in chunks):
            _add_warning(warnings, "forced_split", "a long stretch of speech without pauses was split mid-speech")
        out_segments: List[dict] = []
        out_words: List[dict] = []
        xlit = None
        dropped = 0
        for ci, ch in enumerate(chunks):
            audio_chunk = samples[ch.start:ch.end]
            if engine_name == "whisper":
                text, words, conf = self._decode_english(eng, audio_chunk, ch, ts)
                dropped += int(getattr(eng, "last_dropped", 0) or 0)
            else:
                lg = cached.get(ci)
                if lg is None:
                    lg = eng.logits(audio_chunk)
                text, words, conf, gone = self._decode_indic(eng, lg, lang, ch)
                dropped += int(gone)
            text = strip_control_tokens(text)
            toks = text.split()
            toks, looped = trim_repetition(toks)
            if looped:
                _add_warning(warnings, "repetition_trimmed", "a repeated phrase that looked like a decoder loop was shortened")
            speech_s = sum(sg.duration for sg in ch.segments)
            toks, capped = cap_words(toks, speech_s)
            if capped:
                _add_warning(warnings, "max_length", "the decoder produced more words than the speech could hold; extra words were removed")
            if looped or capped:
                keep = set(range(len(toks)))
                words = [w for i, w in enumerate(words) if i in keep] if words else words
            text = " ".join(toks)
            if not text:
                continue
            # script mode (Hinglish in Roman letters, previews)
            if lang != "en" and scr != "native":
                if xlit is None and (scr == "roman" or lang in ("hi", "kn", "ta")):
                    xlit = self._get_xlit()
                new_text, cw, roman = apply_script(text, lang, scr, xlit=xlit, preview=self.codemix_preview)
                for w in cw:
                    _add_warning(warnings, w["code"], w["message"])
                if roman and words:
                    rt = new_text.split(" ")
                    if len(rt) == len(words):
                        for w, r in zip(words, rt):
                            w["word"] = r
                text = new_text
            start = ch.start / SAMPLE_RATE / factor
            end = ch.end / SAMPLE_RATE / factor
            out_segments.append({"start": round(start, 3), "end": round(end, 3), "text": text})
            if ts:
                for w in words:
                    out_words.append({
                        "word": w["word"],
                        "start": round(w["start"] / factor, 3),
                        "end": round(w["end"] / factor, 3),
                        "confidence": round(float(w["confidence"]), 3),
                    })
        if dropped:
            _add_warning(warnings, UNSURE_DROPPED,
                         f"{dropped} stretch(es) of output were left out because the engine judged them unlikely to "
                         f"be real speech", dropped=dropped)
        full = " ".join(s["text"] for s in out_segments).strip()
        if not full:
            _add_warning(warnings, "no_speech", "no words were recognised in the speech")
        return self._result(full, lang, lang_conf, out_segments, out_words if ts else None, warnings, speed_info,
                            duration, engine_name)

    # ------------------------------------------------------------------ helpers
    def _raise_indic_unavailable(self, lang: str) -> None:
        name = LANGUAGES[lang].name if lang in LANGUAGES else lang
        try:
            s = models.spec("indicconformer-600m")
        except SunbolError:  # pragma: no cover
            s = None
        if s is not None and s.dev_mirror and not models.dev_mirrors_allowed():
            raise ModelUnavailable(
                f"{name} speech-to-text needs the IndicConformer model, which this version can only load from a "
                f"development mirror",
                hint="this install transcribes English; for development and testing only, set SUNBOL_ALLOW_DEV_MIRRORS=1",
                param="language",
            )
        models.ensure("indicconformer-600m")  # raises OFFLINE or the download error

    def _detect_language(self, samples, segs, probs, warnings) -> Tuple[str, float, Dict[int, np.ndarray]]:
        indic_ok = self._indic_ready()
        en_ok = self._english_ready()
        # stage 1: English vs Indian
        if en_ok:
            p_en = None
            if self._lid_ready():
                speech = _speech_prefix(samples, segs, 30.0)
                from .stt.whisper import english_probability

                _l, _p, all_probs = self._get_lid().detect(speech)
                p_en = english_probability(all_probs)
            if not indic_ok:
                if p_en is None:
                    _add_warning(warnings, "low_confidence",
                                 "Indian-language models are not available here, so the audio was treated as English")
                    return "en", 0.5, {}
                if p_en >= 0.5:
                    return "en", p_en, {}
                raise ModelUnavailable(
                    "this does not sound like English, and Indian-language models are not available in this install",
                    hint="pass language=\"en\" to force English; for development and testing only, set "
                         "SUNBOL_ALLOW_DEV_MIRRORS=1 to enable Indian languages",
                    param="language",
                )
            if p_en is not None and p_en >= ENGLISH_GATE:
                return "en", p_en, {}
        if not indic_ok:  # pragma: no cover - guarded by the caller
            raise ModelUnavailable("no speech-to-text engine is available", param="language")
        # stage 2: which Indian language (slice re-ranker with priors)
        eng = self._get_indic()
        chunks = pack_chunks(segs, probs, float(getattr(eng, "max_chunk_s", 25.0)))
        totals: Dict[str, float] = {}
        frames = 0
        cached: Dict[int, np.ndarray] = {}
        speech_s = 0.0
        for ci, ch in enumerate(chunks):
            lg = eng.logits(samples[ch.start:ch.end])
            cached[ci] = lg
            scores, n = eng.language_scores(lg)
            for k, v in scores.items():
                totals[k] = totals.get(k, 0.0) + v * n
            frames += n
            speech_s += sum(sg.duration for sg in ch.segments)
            if speech_s >= LID_SPEECH_S:
                break
        if frames == 0:
            return "hi", 0.0, cached
        adj = {k: v / frames + LID_PRIORS.get(k, -0.08) for k, v in totals.items()}
        best = max(adj, key=adj.get)
        vals = np.array(list(adj.values()))
        p = np.exp((vals - vals.max()) / LID_TEMPERATURE)
        conf = float(1.0 / p.sum())
        return best, conf, cached

    def _decode_indic(self, eng, logits, lang, ch: Chunk):
        text, words, conf = eng.decode(logits, lang)
        # F10 guard, before any script conversion or code-mix routing: drop the whole call when every word is unsure
        if INDIC_MIN_WORD_CONF is not None and words and all(w.confidence < INDIC_MIN_WORD_CONF for w in words):
            return "", [], 0.0, True
        frame_s = float(eng.frame_s)  # seconds per encoder frame, measured from the model; no default
        off = ch.start / SAMPLE_RATE
        wl = [{"word": w.text, "start": off + w.start_frame * frame_s, "end": off + w.end_frame * frame_s,
               "confidence": w.confidence} for w in words]
        return text, wl, conf, False

    def _decode_english(self, eng, audio_chunk, ch: Chunk, ts: bool):
        text, words, conf, _ns = eng.transcribe_chunk(audio_chunk, "en", ts, no_speech_max=WHISPER_NO_SPEECH_MAX,
                                                      min_word_prob=WHISPER_MIN_WORD_PROB,
                                                      min_avg_logprob=WHISPER_MIN_AVG_LOGPROB)
        off = ch.start / SAMPLE_RATE
        wl = [{"word": w.text, "start": off + w.start, "end": off + w.end, "confidence": w.confidence} for w in words]
        return text, wl, conf

    def _result(self, text, language, lang_conf, segments, words, warnings, speed_info, duration, engine) -> Result:
        r = Result()
        r["text"] = text
        r["language"] = language
        r["language_confidence"] = round(float(lang_conf), 3) if language else 0.0
        r["segments"] = segments
        r["words"] = words
        r["warnings"] = warnings
        r["speed"] = speed_info
        r["duration"] = round(float(duration), 3)
        r["engine"] = engine
        return r


def _speech_prefix(samples: np.ndarray, segs, seconds: float) -> np.ndarray:
    parts = []
    total = 0
    limit = int(seconds * SAMPLE_RATE)
    for sg in segs:
        part = samples[sg.start:sg.end]
        parts.append(part[: limit - total])
        total += len(parts[-1])
        if total >= limit:
            break
    return np.concatenate(parts) if parts else samples[:limit]


def _check_script(script: Any) -> str:
    if script is None:
        return "auto"
    if not isinstance(script, str) or script.strip().lower() not in SCRIPT_MODES:
        raise InvalidArgument(
            f"script must be one of auto, native, roman, not {script!r}",
            hint="auto writes Hinglish in Roman letters; native keeps the language's own script",
            param="script",
        )
    return script.strip().lower()


_DEFAULT: Optional[Transcriber] = None
_DEFAULT_LOCK = threading.Lock()


def _default() -> Transcriber:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = Transcriber()
        return _DEFAULT


def transcribe(
    audio: Any,
    *,
    language: Any = "auto",
    script: Any = "auto",
    speed: Any = "off",
    speed_kind: Any = "auto",
    timestamps: bool = False,
) -> Result:
    """Transcribe ``audio`` (path, bytes, or numpy float32 16 kHz mono). See ``Transcriber``."""
    return _default().transcribe(
        audio, language=language, script=script, speed=speed, speed_kind=speed_kind, timestamps=timestamps
    )
