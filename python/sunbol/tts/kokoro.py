"""Kokoro-82M light voices, run directly with onnxruntime (no kokoro/kokoro-onnx package, no espeak).

English uses the misaki lexicons; Hindi (experimental) uses Sunbol's own Devanagari rules.
Output is 24 kHz float32.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..errors import CorruptModel, InvalidArgument
from ..text.g2p import EnglishG2P, hindi_to_phonemes

__all__ = ["KokoroEngine", "KOKORO_VOICES", "SAMPLE_RATE"]

SAMPLE_RATE = 24000
MAX_TOKENS = 510
KOKORO_VOICES = {
    # name: (language, file stem, label)
    "heart": ("en", "af_heart", "English (US), female"),
    "michael": ("en", "am_michael", "English (US), male"),
    "emma": ("en", "bf_emma", "English (UK), female"),
    "alpha": ("hi", "hf_alpha", "Hindi experimental, female"),
    "beta": ("hi", "hf_beta", "Hindi experimental, female"),
    "omega": ("hi", "hm_omega", "Hindi experimental, male"),
    "psi": ("hi", "hm_psi", "Hindi experimental, male"),
}
DEFAULT_VOICE = {"en": "heart", "hi": "alpha"}


class KokoroEngine:
    name = "kokoro"
    sample_rate = SAMPLE_RATE

    def __init__(self, model_dir: Path, threads: Optional[int] = None) -> None:
        import onnxruntime as ort

        d = Path(model_dir)
        try:
            tok = json.loads((d / "tokenizer.json").read_text("utf-8"))
            self.vocab: Dict[str, int] = tok["model"]["vocab"]
        except (OSError, ValueError, KeyError) as e:
            raise CorruptModel(f"Kokoro tokenizer is unreadable: {e}") from None
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, min(4, os.cpu_count() or 1))
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        model = d / "onnx" / "model_quantized.onnx"
        self.sess = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.dir = d
        self.g2p_en = EnglishG2P(d / "lexicon")
        self._voices: Dict[str, np.ndarray] = {}

    def _voice(self, stem: str) -> np.ndarray:
        if stem not in self._voices:
            p = self.dir / "voices" / f"{stem}.bin"
            a = np.fromfile(p, dtype="<f4")
            if a.size % 256:
                raise CorruptModel(f"voice file {p.name} has a bad size")
            self._voices[stem] = a.reshape(-1, 256)
        return self._voices[stem]

    def phonemes(self, text: str, language: str) -> str:
        if language == "en":
            return self.g2p_en(text)
        if language == "hi":
            return hindi_to_phonemes(text)
        raise InvalidArgument(f"the light voice does not speak \"{language}\"", param="language")

    def tokens(self, phonemes: str) -> Tuple[List[int], int]:
        ids = []
        unknown = 0
        for ch in phonemes:
            i = self.vocab.get(ch)
            if i is None:
                unknown += 1
                continue
            ids.append(i)
        return ids, unknown

    def synthesize(self, text: str, language: str, voice: Optional[str] = None, speed: float = 1.0) -> Tuple[np.ndarray, Dict]:
        name = voice or DEFAULT_VOICE.get(language)
        if name not in KOKORO_VOICES or KOKORO_VOICES[name][0] != language:
            raise InvalidArgument(f"unknown light voice \"{voice}\" for {language}", param="voice")
        stem = KOKORO_VOICES[name][1]
        ph = self.phonemes(text, language)
        ids, unknown = self.tokens(ph)
        info = {"unknown_symbols": unknown, "truncated": False}
        if len(ids) > MAX_TOKENS - 2:
            ids = ids[: MAX_TOKENS - 2]
            info["truncated"] = True
        if not ids:
            return np.zeros(0, np.float32), info
        style = self._voice(stem)[min(len(ids), self._voice(stem).shape[0] - 1)][None, :].astype(np.float32)
        feeds = {
            self.input_names[0]: np.array([[0] + ids + [0]], dtype=np.int64),
            "style": style,
            "speed": np.array([speed], dtype=np.float32),
        }
        audio = self.sess.run(None, feeds)[0].reshape(-1).astype(np.float32)
        return audio, info
